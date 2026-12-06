"""SEN12MS-CR (Ebel et al., 2020) in the compact array format: real cloud damage on satellite images.

Each patch (256 x 256 px, one place on Earth, one season) has a Sentinel-1 radar image, a cloud-free
Sentinel-2 optical image and a cloudy Sentinel-2 image of the same place taken close in time. Read from the
Hugging Face copy `mespinosami/sen12mscr` (8-bit 3-channel renderings, Parquet shards of ~1,700 patches).

Three "sensors" per patch, all DINOv2-small patch tokens (7x7 grid + CLS = 50 x 384, then PCA to 128):
  t : optical image (cloud-free in train / valid / test; cloudy in `test_cloudy`)   - the JEPA target sensor
  a : radar channel 1 (rendered as a grey image)
  v : radar channel 2 (rendered as a grey image)
Radar sees through clouds, so clouds damage only `t`, and in a natural, unsimulated way. The 50 tokens of the three
sensors cover the same ground (co-registered), so token k of every sensor is the same 32 x 32 m^2 cell.

Task (regression): y = mean excess-green index (2g - r - b) of the cloud-free optical image, standardised: how much
vegetation the patch holds. Also stored per patch: `cf`, the fraction of pixels the clouds changed (|grey(cloudy) -
grey(clear)| > 0.1), the severity of the natural damage.

Splits: train = training shards 0..n_train_shards-1, valid = part of the next training shard, test = test shards
0..n_test_shards-1 (the dataset's own train/test split), plus `test_cloudy` = the test patches with the cloudy
optical image in place of the clear one.
"""
import io
import time

import numpy as np
import torch

from .mustardpp import _finish

REPO = 'mespinosami/sen12mscr'
COMPACT = 'sen12_compact.npz'


def _shards():
    from huggingface_hub import HfApi
    files = HfApi().list_repo_files(REPO, repo_type='dataset')
    tr = sorted(f for f in files if f.startswith('data/train-') and f.endswith('.parquet'))
    te = sorted(f for f in files if f.startswith('data/test-') and f.endswith('.parquet'))
    return tr, te


def _rows(fname):
    """Yield (s1, s2, s2_cloudy) uint8 arrays (256, 256, 3) from one shard, then delete the shard."""
    import os
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from PIL import Image
    path = hf_hub_download(REPO, fname, repo_type='dataset')
    pf = pq.ParquetFile(path)
    for rg in range(pf.num_row_groups):
        tab = pf.read_row_group(rg, columns=['s1', 's2', 's2_cloudy']).to_pydict()
        for s1, s2, s2c in zip(tab['s1'], tab['s2'], tab['s2_cloudy']):
            yield tuple(np.asarray(Image.open(io.BytesIO(x['bytes'])).convert('RGB')) for x in (s1, s2, s2c))
    os.remove(os.path.realpath(path))


@torch.no_grad()
def _tokens(model, imgs, dev, bs=256):
    """uint8 (N, H, W, 3) -> DINOv2 CLS + 7x7 pooled patch tokens (N, 50, 384)."""
    mean = torch.tensor((0.485, 0.456, 0.406), device=dev).view(1, 3, 1, 1)
    std = torch.tensor((0.229, 0.224, 0.225), device=dev).view(1, 3, 1, 1)
    out = np.zeros((len(imgs), 50, 384), np.float32)
    for i in range(0, len(imgs), bs):
        x = torch.from_numpy(imgs[i:i + bs]).to(dev).permute(0, 3, 1, 2).float() / 255
        x = torch.nn.functional.interpolate(x, size=224, mode='bilinear', antialias=True, align_corners=False)
        h = model(pixel_values=((x - mean) / std).half()).last_hidden_state.float()
        cls, p = h[:, :1], h[:, 1:].reshape(-1, 16, 16, 384).permute(0, 3, 1, 2)
        grid = torch.nn.functional.adaptive_avg_pool2d(p, 7).flatten(2).transpose(1, 2)
        out[i:i + len(x)] = torch.cat([cls, grid], 1).cpu().numpy()
    return out


def _grey(img):
    return img.astype(np.float32).mean(-1) / 255


def _encode(S1, S2, S2C, model, dev, cloudy):
    S1, S2, S2C = np.stack(S1), np.stack(S2), np.stack(S2C)
    rgb = S2.astype(np.float32) / 255
    y = (2 * rgb[..., 1] - rgb[..., 0] - rgb[..., 2]).mean((1, 2))
    cf = (np.abs(_grey(S2C) - _grey(S2)) > 0.1).mean((1, 2)).astype(np.float32)
    grey = lambda ch: np.repeat(S1[..., ch:ch + 1], 3, -1)
    d = dict(t=_tokens(model, S2, dev), a=_tokens(model, grey(1), dev), v=_tokens(model, grey(2), dev),
             y=y.astype(np.float32), cf=cf, s1mean=S1.reshape(len(S1), -1, 3).mean(1))
    if cloudy:
        d['t_cloudy'] = _tokens(model, S2C, dev)
    return d


def _collect(files, limit, model, dev, cloudy=False):
    """Decode and encode one shard at a time (raw images of a whole split would not fit in memory)."""
    parts, n = [], 0
    for f in files:
        S1, S2, S2C = [], [], []
        for s1, s2, s2c in _rows(f):
            S1.append(s1); S2.append(s2); S2C.append(s2c)
            if n + len(S1) >= limit:
                break
        parts.append(_encode(S1, S2, S2C, model, dev, cloudy))
        n += len(S1)
        print(f'  {f}: {n} patches so far', flush=True)
        if n >= limit:
            break
    d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    m = d.pop('s1mean')
    print(f'  radar channel means {m.mean(0).round(1)}, corr(ch1, ch2) of patch means '
          f'{np.corrcoef(m[:, 1], m[:, 2])[0, 1]:.2f}; cloud fraction mean {d["cf"].mean():.2f}')
    return d


def build_sen12(out_path, n_train_shards=6, n_valid=1500, n_test_shards=2, pca=128, seed=0):
    from transformers import AutoModel
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = AutoModel.from_pretrained('facebook/dinov2-small').to(dev).eval().half()
    tr, te = _shards()
    print(f'{len(tr)} train shards, {len(te)} test shards')
    t0 = time.time()
    parts = {'train': _collect(tr[:n_train_shards], 10 ** 9, model, dev),
             'valid': _collect(tr[n_train_shards:n_train_shards + 1], n_valid, model, dev),
             'test': _collect(te[:n_test_shards], 10 ** 9, model, dev, cloudy=True)}
    print(f'encoded in {time.time() - t0:.0f}s')
    raw = {}
    for s, d in parts.items():
        L = d['t'].shape[1]
        raw[s] = dict(t=d['t'], a=d['a'], v=d['v'], tm=np.ones((len(d['y']), L), bool),
                      am=np.ones((len(d['y']), L), bool), vm=np.ones((len(d['y']), L), bool), y=d['y'], cf=d['cf'])
    tc = parts['test']
    raw['test_cloudy'] = dict(raw['test'], t=tc['t_cloudy'])
    return _finish(raw, out_path, pca, seed, ref='train')
