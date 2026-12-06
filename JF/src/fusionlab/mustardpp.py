"""MUStARD++ (Ray et al., LREC 2022) in the compact array format: sarcasm in TV-show dialogue.

Three modalities per utterance, all from frozen encoders run once:
  t : the transcript          all-MiniLM-L6-v2 token states (<= 32 tokens x 384)
  a : the speech              wav2vec2-base last hidden states, averaged into 16 equal time bins (16 x 768)
  v : the video               DINOv2-small CLS token of one frame per time bin (16 x 384)
Audio and video share the same 16 time bins, so step k of `a` and step k of `v` cover the same instant
(needed for the fine-grained cross-modal residual of the predictability signature). Text has no timestamps.

Task (regression): y = valence (1-9, standardised). Also stored: arousal (`aro`), sarcasm 0/1 (`sar`) and
sarcasm type (`sty`: 0 none, 1 propositional, 2 illocutionary, 3 embedded, 4 like-prefixed).
Splits: utterances, stratified by sarcasm x show (seed 0): 65% train, 10% valid, 25% test.
`pre`: label-free pretraining clips = the train utterances plus the context videos of train scenes (no test or
valid scene is ever seen in pretraining).

Videos come from the authors' public Google Drive folders (listed through Drive's embedded folder view, so no
50-file limit); annotations from the authors' GitHub repository.
"""
import concurrent.futures as cf
import os
import re
import subprocess
import time

import numpy as np
import torch

from .data import save_compact

CSV_URL = 'https://raw.githubusercontent.com/apoorva-nunna/MUStARD_Plus_Plus/main/mustard%2B%2B_text.csv'
FOLDERS = {'utt': '1xcvGIPGzrcNKkNBwBSoik9sh_SDSH2ov', 'ctx': '1SGwzoVI6SvJ77zdqgYTDrUat49Vjd_sN'}
COMPACT = 'mustardpp_compact.npz'
N_BINS, MAX_SEC, SR = 16, 20.0, 16000
STY = {'NONE': 0, 'PRO': 1, 'ILL': 2, 'EMB': 3, 'LIK': 4}
AUD_MODEL = 'facebook/wav2vec2-base'


# ----------------------------------------------------------------------------- download
def list_folder(folder_id):
    """[(file name, file id)] of a public Drive folder, via the embedded folder view (lists every file)."""
    import requests
    html = requests.get(f'https://drive.google.com/embeddedfolderview?id={folder_id}', timeout=60).text
    pairs = re.findall(r'id="entry-([\w-]+)".*?class="flip-entry-title">([^<]+)<', html, flags=re.S)
    return [(name.strip(), fid) for fid, name in pairs if not name.startswith('Copy of')]


def _download(fid, path, tries=4):
    import requests
    if os.path.exists(path) and os.path.getsize(path) > 10_000:
        return True
    for k in range(tries):
        try:
            r = requests.get('https://drive.usercontent.google.com/download',
                             params={'id': fid, 'export': 'download', 'confirm': 't'}, timeout=120, stream=True)
            if r.status_code == 200 and 'text/html' not in r.headers.get('content-type', ''):
                with open(path + '.part', 'wb') as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
                os.replace(path + '.part', path)
                return True
        except Exception as e:                       # network hiccup: back off and retry
            print('  retry', os.path.basename(path), type(e).__name__)
        time.sleep(2 * (k + 1))
    return False


def download_videos(dest, workers=8):
    os.makedirs(dest, exist_ok=True)
    jobs = []
    for kind, fid in FOLDERS.items():
        items = list_folder(fid)
        print(f'{kind}: {len(items)} files listed')
        jobs += [(f, os.path.join(dest, name)) for name, f in items]
    t0, ok = time.time(), 0
    with cf.ThreadPoolExecutor(workers) as ex:
        for i, res in enumerate(ex.map(lambda j: _download(*j), jobs)):
            ok += res
            if (i + 1) % 300 == 0:
                print(f'  {i + 1}/{len(jobs)} downloaded ({time.time() - t0:.0f}s)', flush=True)
    print(f'videos: {ok}/{len(jobs)} ok in {time.time() - t0:.0f}s')
    return dest


# ----------------------------------------------------------------------------- per-clip decoding
def _audio(path):
    """Mono 16 kHz float32 waveform of the first MAX_SEC seconds (ffmpeg)."""
    cmd = ['ffmpeg', '-v', 'quiet', '-i', path, '-t', str(MAX_SEC), '-ac', '1', '-ar', str(SR), '-f', 'f32le', '-']
    out = subprocess.run(cmd, capture_output=True).stdout
    return np.frombuffer(out, np.float32)


def _frames(path, n=N_BINS):
    """One RGB frame at the centre of each of n equal time bins (within the first MAX_SEC seconds)."""
    import cv2
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or int(fps * 3)
    total = min(total, int(fps * MAX_SEC))
    frames = []
    for k in range(n):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int((k + 0.5) * total / n))
        ok, fr = cap.read()
        frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB) if ok else None)
    cap.release()
    good = [f for f in frames if f is not None]
    if not good:
        return None
    return [f if f is not None else good[0] for f in frames]


@torch.no_grad()
def _encode_clips(paths, dev):
    """-> audio (N, 16, 768), video (N, 16, 384), ok mask (N,)."""
    from torchvision import transforms as T
    from transformers import AutoModel, Wav2Vec2Model
    from PIL import Image
    wav = Wav2Vec2Model.from_pretrained(AUD_MODEL).to(dev).eval()
    img = AutoModel.from_pretrained('facebook/dinov2-small').to(dev).eval().half()
    tf = T.Compose([T.Resize(224, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224), T.ToTensor(),
                    T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
    A = np.zeros((len(paths), N_BINS, 768), np.float32)
    V = np.zeros((len(paths), N_BINS, 384), np.float32)
    ok = np.zeros(len(paths), bool)
    t0 = time.time()

    def load(p):
        return _audio(p), _frames(p)

    with cf.ThreadPoolExecutor(4) as ex:
        for i, (w, fr) in enumerate(ex.map(load, paths)):
            if fr is None or len(w) < SR // 4:
                continue
            x = torch.from_numpy((w - w.mean()) / (w.std() + 1e-6)).to(dev)[None]
            h = wav(x).last_hidden_state[0]                                      # (frames at 50 Hz, 768)
            edges = np.linspace(0, h.shape[0], N_BINS + 1).astype(int)
            A[i] = torch.stack([h[edges[k]:max(edges[k + 1], edges[k] + 1)].mean(0) for k in range(N_BINS)]).cpu().numpy()
            px = torch.stack([tf(Image.fromarray(f)) for f in fr]).to(dev).half()
            V[i] = img(pixel_values=px).last_hidden_state[:, 0].float().cpu().numpy()
            ok[i] = True
            if (i + 1) % 200 == 0:
                print(f'  clips {i + 1}/{len(paths)} ({time.time() - t0:.0f}s)', flush=True)
    return A, V, ok


# ----------------------------------------------------------------------------- build
def _split(df, seed=0):
    rng = np.random.default_rng(seed)
    out = np.empty(len(df), object)
    for _, g in df.groupby(['Sarcasm', 'SHOW']):
        idx = rng.permutation(g.index.values)
        n = len(idx)
        n_te, n_va = int(round(0.25 * n)), int(round(0.10 * n))
        out[df.index.get_indexer(idx[:n_te])] = 'test'
        out[df.index.get_indexer(idx[n_te:n_te + n_va])] = 'valid'
        out[df.index.get_indexer(idx[n_te + n_va:])] = 'train'
    return out


def build_mustardpp(out_path, video_dir='/tmp/mpp_videos', pca=128, seed=0):
    import pandas as pd
    from .coco import _text_tokens
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    df = pd.read_csv(CSV_URL)
    utt = df[df.KEY.str.endswith('_u')].reset_index(drop=True)
    ctx_text = df[df.KEY.str.contains('_c')].groupby('SCENE').SENTENCE.apply(lambda s: ' '.join(map(str, s)))
    utt['split'] = _split(utt, seed)
    print(utt.split.value_counts().to_dict())
    download_videos(video_dir)
    train_scenes = set(utt.SCENE[utt.split == 'train'])
    clips = [dict(path=os.path.join(video_dir, k + '.mp4'), text=str(s), split=sp, row=i)
             for i, (k, s, sp) in enumerate(zip(utt.KEY, utt.SENTENCE, utt.split))]
    clips += [dict(path=os.path.join(video_dir, sc + '_c.mp4'), text=ctx_text.get(sc, ''), split='ctx', row=-1)
              for sc in sorted(train_scenes)]
    clips = [c for c in clips if os.path.exists(c['path'])]
    print(f'{len(clips)} clips on disk ({sum(c["split"] == "ctx" for c in clips)} context)')
    A, V, ok = _encode_clips([c['path'] for c in clips], dev)
    Tt, Tm = _text_tokens([c['text'] for c in clips], dev)
    clips = [c for c, o in zip(clips, ok) if o]
    A, V, Tt, Tm = A[ok], V[ok], Tt[ok], Tm[ok]
    print(f'{len(clips)} clips decoded')
    split = np.array([c['split'] for c in clips])
    rows = np.array([c['row'] for c in clips])
    raw = {}
    for s in ('train', 'valid', 'test', 'pre'):
        sel = np.isin(split, ['train', 'ctx']) if s == 'pre' else split == s
        r = rows[sel]
        lab = utt.iloc[np.maximum(r, 0)]
        has = r >= 0
        raw[s] = dict(t=Tt[sel], a=A[sel], v=V[sel], tm=Tm[sel], am=np.ones(A[sel].shape[:2], bool),
                      vm=np.ones(V[sel].shape[:2], bool),
                      y=np.where(has, lab.Valence.values, np.nan).astype(np.float32),
                      aro=np.where(has, lab.Arousal.values, np.nan).astype(np.float32),
                      sar=np.where(has, lab.Sarcasm.values, -1).astype(np.int8),
                      sty=np.where(has, lab.Sarcasm_Type.map(STY).fillna(0).values, -1).astype(np.int8))
    return _finish(raw, out_path, pca, seed, ref='pre')


def _finish(raw, out_path, pca, seed, ref='train'):
    """PCA per modality (fitted on real tokens of the `ref` split), standardise y with train, save."""
    rng = np.random.default_rng(seed)
    meta = {}
    for m in ('t', 'a', 'v'):
        X = raw[ref][m][raw[ref][m + 'm']]
        mu = X.mean(0)
        sub = X[rng.choice(len(X), min(len(X), 200_000), replace=False)] - mu
        _, S, Vt = np.linalg.svd(sub, full_matrices=False)
        k = min(pca, Vt.shape[0])
        P = Vt[:k].T
        scale = ((X - mu) @ P).std() + 1e-6
        meta[f'pca_var_{m}'] = np.array(float((S[:k] ** 2).sum() / (S ** 2).sum()), np.float32)
        for s in raw:
            raw[s][m] = (((raw[s][m] - mu) @ P) / scale).astype(np.float32) * raw[s][m + 'm'][..., None]
    y_tr = raw['train']['y']
    mu_y, sd_y = np.nanmean(y_tr), np.nanstd(y_tr)
    for s in raw:
        raw[s]['y'] = np.nan_to_num((raw[s]['y'] - mu_y) / sd_y).astype(np.float32)
    meta.update(y_mean=np.array(mu_y, np.float32), y_std=np.array(sd_y, np.float32))
    raw['meta'] = meta
    print({k: float(v) for k, v in meta.items()}, {s: len(raw[s]['y']) for s in raw if s != 'meta'})
    save_compact(raw, out_path)
    return out_path
