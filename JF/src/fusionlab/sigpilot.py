"""Part II pilot P1/P2: predictability signature (N1), JEPA test-time probe (N4) and innovation-driven precision
(N2) on frozen experts, compared with the product of experts, the notebook-16 parity check and oracle drop.

Tuning uses validation clips with self-made corruptions only (noise lambda = 1, random swap). Held out at test:
noise lambda = 0.5, dead sensor, two noisy inputs, and natural damage where the dataset has it (clouds).
"""
import os
import time

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from . import pretrain, runner, signature as G, screen16 as X, surprise as S
from .runtime import BASE, RT

KS = [0.5, 1, 2, 4]
A0S, RHOS = [1, 4, 16], [0.05, 0.2, 1.0]


def temper(s, k):
    s = torch.nan_to_num(s, nan=0.0)
    return torch.where(s > 1, s.clamp(min=1e-6) ** (-k), torch.ones_like(s))


class Scores:
    """Everything the detectors need, standardised with clean validation clips."""

    def __init__(self, sig, dets, std, scale, coarse):
        self.sig, self.dets, self.std, self.scale, self.coarse = sig, dets, std, scale, coarse

    def __call__(self, mus, lvs, H, K):
        raw, steps = self.sig.raw(H, K)
        z = {k: self.std[k](raw[k]) for k in ('intra', 'fine', 'grad')}
        mu_c, sd_c, cc = self.coarse                     # parity z re-standardised on clean VALID clips
        zc = (self.dets.z(mus, lvs)['parity'][0] - mu_c) / sd_c
        z['coarse'] = zc
        susp = {'parity': zc / cc,
                'intra': torch.maximum(z['intra'] / self.std['intra'].hi, z['intra'] / self.std['intra'].lo),
                'grad': z['grad'] / self.std['grad'].hi}
        fine = torch.nan_to_num(z['fine'] / self.std['fine'].hi, nan=0.0) if self.sig.fine else torch.zeros_like(zc)
        susp['sig'] = torch.stack([susp['intra'], fine, susp['parity']], 0).max(0).values
        n, Sm = self.scale.evidence(steps)
        return dict(z=z, susp=susp, n=n, S=Sm)


def weights(method, sc, oracle_mods=()):
    det, _, par = method
    B = sc['n'].shape[0]
    if det == 'poe':
        return None
    if det == 'oracle':
        w = torch.ones(B, len(BASE))
        for m in oracle_mods:
            w[:, BASE.index(m)] = 1e-6
        return w
    if det == 'n2':
        return G.n2_weights(sc['n'], sc['S'], *par)
    if det == 'n2+parity':
        return G.n2_weights(sc['n'], sc['S'], *par[:2]) * temper(sc['susp']['parity'], par[2])
    return temper(sc['susp'][det], par)


def run(ds, cfg, group, objectives, aligned, natural=None, conflict=False, train_cap=8000):
    """natural: (name, {modality: split}) for a natural-damage condition on the test clips, or None."""
    out = cfg['out_dir']
    rows, det_rows, typ_rows, conf_rows = [], [], [], []
    feat_mean = {m: RT.DATA['train'][m][RT.DATA['train'][m + 'm']].mean(0).to(RT.DEV) for m in BASE}
    perm = {s: torch.randperm(RT.N_SPLIT[s], generator=torch.Generator().manual_seed(130)) for s in RT.N_SPLIT}
    for obj in objectives:
        for seed in cfg['seeds']:
            t0 = time.time()
            experts, _, marg = pretrain.pretrain_or_load(obj, BASE, group, seed, cfg)
            model, _ = runner.build_model(experts, obj, 'frozen', 'poe', BASE, cfg, seed, marg, group)
            clean = dict(name='clean', kind='clean')
            mu_tr, lv_tr, H_tr, K_tr, _ = G.collect(model, 'train', clean, perm['train'], feat_mean)
            sub = torch.randperm(len(mu_tr), generator=torch.Generator().manual_seed(seed))[:train_cap]
            sig = G.Signature(aligned, seed=seed, epochs=cfg.get('sig_epochs', 15)).fit(
                {m: H_tr[m][sub] for m in BASE}, {m: K_tr[m][sub] for m in BASE})
            dets = X.Detectors().fit(mu_tr, lv_tr)
            del H_tr, K_tr
            # clean validation -> standardisation and step scale
            mu_v, lv_v, H_v, K_v, y_v = G.collect(model, 'valid', clean, perm['valid'], feat_mean)
            raw_v, steps_v = sig.raw(H_v, K_v)
            std = {k: G.TwoSided().fit(raw_v[k]) for k in ('intra', 'grad')}
            std['fine'] = G.TwoSided().fit(raw_v['fine']) if sig.fine else G.TwoSided().fit(torch.ones_like(raw_v['intra']))
            zv = dets.z(mu_v, lv_v)['parity'][0]           # the ridge parity overfits train: standardise on valid
            mu_c, sd_c = zv.mean(0), zv.std(0) + 1e-6
            cc = torch.quantile((zv - mu_c) / sd_c, 0.99, dim=0).clamp(min=0.5)
            sc_fn = Scores(sig, dets, std, G.StepScale().fit(steps_v), (mu_c, sd_c, cc))
            std['coarse'] = type('C', (), {'hi': cc})()
            # validation with self-made corruptions -> tune each method's strength
            val = {}
            for c_ in [clean] + [dict(name=f'noise[{m}]', kind='noise', m=m, lam=1.0) for m in BASE] + \
                      [dict(name=f'swap[{m}]', kind='swap', m=m) for m in BASE]:
                mu, lv, H, K, y = G.collect(model, 'valid', c_, perm['valid'], feat_mean)
                val[c_['name']] = (mu, lv, y, sc_fn(mu, lv, H, K))

            def vscore(method):
                outs = {}
                for nm, (mu, lv, y, sc) in val.items():
                    outs[nm] = S.fused(model, mu, lv, weights(method, sc))
                yc = val['clean'][2]
                tau = float(np.mean((yc - outs['clean'][0]) ** 2 / outs['clean'][1]))
                return tau, np.mean([S.metrics(val[n][2], m_, v_, tau)['NLL'] for n, (m_, v_) in outs.items()])

            methods = {'poe': ('poe', 'poe', None)}
            for d in ('parity', 'intra', 'grad', 'sig'):
                k = min(KS, key=lambda k: vscore((d, 'temper', k))[1])
                methods[f'{d}|temper'] = (d, 'temper', k)
            a0, rho = min(((a, r) for a in A0S for r in RHOS), key=lambda p: vscore(('n2', 'n2', p))[1])
            methods['n2'] = ('n2', 'n2', (a0, rho))
            kp = min(KS, key=lambda k: vscore(('n2+parity', 'n2', (a0, rho, k)))[1])
            methods['n2+parity'] = ('n2+parity', 'n2', (a0, rho, kp))
            taus = {nm: vscore(sp)[0] for nm, sp in methods.items()}
            taus['oracle'] = taus['poe']
            # test
            conds = S.conditions()
            if natural:
                conds.append(dict(name=natural[0], kind='natural', ms=tuple(natural[1]), alt=natural[1]))
            ref = {}
            for cd in conds:
                mu, lv, H, K, y = G.collect(model, 'test', cd, perm['test'], feat_mean, alt=cd.get('alt'))
                sc = sc_fn(mu, lv, H, K)
                bad = cd.get('ms', (cd['m'],) if 'm' in cd else ())
                heldout = cd['kind'] in ('dead', 'noise2', 'natural') or (cd['kind'] == 'noise' and cd.get('lam') == 0.5)
                for nm, sp in list(methods.items()) + [('oracle', ('oracle', 'oracle', None))]:
                    m_, v_ = S.fused(model, mu, lv, weights(sp, sc, bad))
                    r = dict(dataset=ds, objective=obj, seed=seed, cond=cd['name'], kind=cd['kind'], heldout=heldout,
                             method=nm, par=str(sp[2]), **S.metrics(y, m_, v_, taus[nm]))
                    sd = np.sqrt(v_ * taus[nm])
                    if cd['kind'] == 'clean':
                        ref[nm] = (sd, r['MAE'], r['SD'])
                        if conflict and nm in ('poe', 'n2', 'sig|temper', 'parity|temper'):
                            sar = RT.DATA['test']['sar'].numpy()
                            for lab in (0, 1):
                                sel = sar == lab
                                conf_rows.append(dict(dataset=ds, objective=obj, seed=seed, method=nm, sarcastic=lab,
                                                      **S.metrics(y[sel], m_[sel], v_[sel], taus[nm])))
                    else:
                        r['AUROC_sd'] = S.auroc(ref[nm][0], sd)
                        r['TR'] = (r['SD'] / ref[nm][2]) / (r['MAE'] / ref[nm][1])
                    rows.append(r)
                # detectors: clip score = max over modalities; localisation = argmax
                for dname, s in sc['susp'].items():
                    s = torch.nan_to_num(s, nan=0.0)
                    if cd['kind'] == 'clean':
                        ref['det_' + dname] = s.max(1).values.numpy()
                        continue
                    dr = dict(dataset=ds, objective=obj, seed=seed, cond=cd['name'], kind=cd['kind'], heldout=heldout,
                              detector=dname, AUROC=S.auroc(ref['det_' + dname], s.max(1).values.numpy()))
                    if len(bad) == 1:
                        dr['loc_acc'] = float(np.mean(s.argmax(1).numpy() == BASE.index(bad[0])))
                    if cd['kind'] == 'natural' and 'cf' in RT.DATA['test']:
                        j = BASE.index(bad[0])
                        dr['spearman_cf'] = spearmanr(s[:, j].numpy(), RT.DATA['test']['cf'].numpy()).correlation
                    det_rows.append(dr)
                # fault type from the signature, for the damaged modality (or every modality on clean clips)
                t = G.classify(sc['z'], std)
                if cd['kind'] == 'clean':
                    for j, m in enumerate(BASE):
                        typ_rows.append(dict(dataset=ds, objective=obj, seed=seed, cond='clean', kind='clean', modality=m,
                                             **{f'p_{c}': float(np.mean(t[:, j].numpy() == i))
                                                for i, c in enumerate(['none', 'noise', 'dead', 'cross'])}))
                    if conflict:
                        sar = RT.DATA['test']['sar'].numpy()
                        for j, m in enumerate(BASE):
                            for ch in ('intra', 'fine', 'coarse'):
                                zz = sc['z'][ch][:, j].numpy()
                                if np.isnan(zz).all():
                                    continue
                                conf_rows.append(dict(dataset=ds, objective=obj, seed=seed, method=f'z_{ch}', modality=m,
                                                      AUROC_sarcastic=S.auroc(zz[sar == 0], zz[sar == 1])))
                elif len(bad) == 1:
                    j = BASE.index(bad[0])
                    typ_rows.append(dict(dataset=ds, objective=obj, seed=seed, cond=cd['name'], kind=cd['kind'], modality=bad[0],
                                         **{f'p_{c}': float(np.mean(t[:, j].numpy() == i))
                                            for i, c in enumerate(['none', 'noise', 'dead', 'cross'])}))
            for nm, df in (('rows', rows), ('detectors', det_rows), ('types', typ_rows), ('conflict', conf_rows)):
                pd.DataFrame(df).to_csv(os.path.join(out, f'sig_{ds}_{nm}.csv'), index=False)
            print(ds, obj, seed, {k: v[2] for k, v in methods.items()}, f'{time.time() - t0:.0f}s', flush=True)
    return summarise(ds, out)


def summarise(ds, out):
    R = pd.read_csv(os.path.join(out, f'sig_{ds}_rows.csv'))
    D = pd.read_csv(os.path.join(out, f'sig_{ds}_detectors.csv'))
    T = pd.read_csv(os.path.join(out, f'sig_{ds}_types.csv'))
    lines = [f'== {ds}: fusion (mean over seeds; NLL lower is better)']
    c = R[R.kind != 'clean']
    g = lambda d, col: d.groupby(['objective', 'method', 'seed'])[col].mean().groupby(['objective', 'method']).mean()
    B = pd.DataFrame({'clean_NLL': g(R[R.kind == 'clean'], 'NLL'), 'seen_NLL': g(c[~c.heldout], 'NLL'),
                      'held_NLL': g(c[c.heldout], 'NLL'), 'corr_MAE': g(c, 'MAE'), 'Cov90': g(c, 'Cov90'),
                      'TR': g(c, 'TR'), 'AUROC_sd': g(c, 'AUROC_sd')})
    if (R.kind == 'natural').any():
        B['natural_NLL'] = g(R[R.kind == 'natural'], 'NLL')
        B['natural_Cov90'] = g(R[R.kind == 'natural'], 'Cov90')
    lines.append(B.round(3).to_string())
    lines.append('\nper kind NLL')
    lines.append(c.groupby(['objective', 'kind', 'method']).NLL.mean().unstack('method').round(3).to_string())
    lines.append('\n== detectors: AUROC clean vs damaged (0.5 = chance), localisation accuracy')
    lines.append(D.groupby(['objective', 'kind', 'detector'])[['AUROC', 'loc_acc']].mean().unstack('detector').round(3).to_string())
    if 'spearman_cf' in D:
        lines.append('\nnatural damage: Spearman(score of damaged modality, cloud fraction)')
        lines.append(D[D.kind == 'natural'].groupby(['objective', 'detector']).spearman_cf.mean().round(3).to_string())
    lines.append('\n== fault type from the signature (share of clips) for the damaged modality')
    lines.append(T.groupby(['objective', 'kind', 'modality'])[['p_none', 'p_noise', 'p_dead', 'p_cross']].mean().round(3).to_string())
    p = os.path.join(out, f'sig_{ds}_conflict.csv')
    if os.path.exists(p) and os.path.getsize(p) > 5:
        C = pd.read_csv(p)
        if 'AUROC_sarcastic' in C:
            lines.append('\n== conflict: do the signature channels rise on sarcastic clean clips? (AUROC, 0.5 = no)')
            lines.append(C.dropna(subset=['AUROC_sarcastic']).groupby(['objective', 'modality', 'method'])
                         .AUROC_sarcastic.mean().unstack('method').round(3).to_string())
        if 'NLL' in C:
            lines.append('\nclean NLL / MAE by sarcasm')
            lines.append(C.dropna(subset=['NLL']).groupby(['objective', 'method', 'sarcastic'])[['NLL', 'MAE', 'Cov90']]
                         .mean().round(3).to_string())
    txt = '\n'.join(lines)
    with open(os.path.join(out, f'headline_sig_{ds}.txt'), 'w') as f:
        f.write(txt)
    print(txt)
    return txt
