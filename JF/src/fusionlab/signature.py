"""Predictability signature (N1), JEPA test-time probe (N4) and innovation-driven precision (N2). Part II pilot.

All three read the FROZEN expert encoders' per-step states h_m (B, L, d_model), i.e. the JEPA representation before
pooling, and are fitted on clean, unlabelled training clips only.

N1  three residuals per modality m, each a "how well can this be predicted" check:
      intra  : mask 30% of m's own steps, predict them from the rest of m (a small transformer).  Noise breaks it;
               a dead (constant) sensor makes it TOO easy, so it is scored two-sided.
      fine   : predict m's step k from the other modalities' step k (only where steps are aligned in time or space).
      coarse : predict m's pooled belief from the others' beliefs (the learned parity check of notebook 16).
    Each failure leaves its own pattern (noise: all up; dead: intra below the clean range; swap: intra normal,
    cross-modal up; genuine conflict such as sarcasm: only the coarse one up).
N4  size of the gradient that the intra-modal JEPA loss of this clip would send to the predictor's last layer
    (closed form). Unfamiliar inputs ask for large updates even when the belief looks calm.
N2  each expert's precision gets an unknown per-clip scale lambda ~ Gamma(a0, a0) (prior mean 1). Every step's
    residual r (scaled so that clean steps average 1; two-sided for intra) is evidence about it, and the posterior
    mean E[lambda] = (a0 + rho n / 2) / (a0 + rho sum(r) / 2) multiplies the precision in the product of experts
    (capped at 1). This is the variational-Bayes noise-adaptive Kalman update, applied per clip and per modality.
"""
import math
import zlib

import numpy as np
import torch
import torch.nn as nn

from .batching import get_batch
from .models import expert_beliefs
from .runtime import BASE, RT
from .surprise import _corrupt


# ----------------------------------------------------------------------------- frozen states under a condition
def _states(expert, x, mask):
    bb = expert.backbone
    h = bb.inp(x) + bb.pos[:, :x.size(1)]
    return bb.tf(h, src_key_padding_mask=~mask)


@torch.no_grad()
def collect(model, split, cond, perm, feat_mean, seed=123, alt=None):
    """-> mus, lvs (B, M, d) and per-modality states H[m] (B, L, dm) and masks K[m] (B, L), on CPU.
    alt: {modality: split} replaces a modality's input with the same clips from another split (natural damage)."""
    experts = model['experts']
    g = torch.Generator(device=RT.DEV).manual_seed(seed + zlib.crc32(cond['name'].encode()) % 10_000)
    n = RT.N_SPLIT[split]
    MU, LV, H, K = [], [], {m: [] for m in BASE}, {m: [] for m in BASE}
    for i in range(0, n, 512):
        idx = torch.arange(i, min(n, i + 512))
        b = get_batch(split, idx, BASE, g)
        xs, masks = _corrupt(b, cond, split, idx, g, perm, feat_mean)
        for m, s in (alt or {}).items():
            xs[m] = RT.DATA[s][m][idx].to(RT.DEV)
            masks[m] = RT.DATA[s][m + 'm'][idx].to(RT.DEV)
        mus, lvs = expert_beliefs(experts, b, masks, xs)
        MU.append(mus.cpu()); LV.append(lvs.cpu())
        for m in BASE:
            x, mk = xs.get(m, b[m]), masks.get(m, b[m + 'm'])
            H[m].append(_states(experts[m], x, mk).cpu()); K[m].append(mk.cpu())
    return (torch.cat(MU), torch.cat(LV), {m: torch.cat(H[m]) for m in BASE}, {m: torch.cat(K[m]) for m in BASE},
            RT.DATA[split]['y'].numpy().astype(np.float64))


# ----------------------------------------------------------------------------- residual predictors
class Intra(nn.Module):
    """Masked-step predictor inside one modality's JEPA states."""

    def __init__(self, dm, L):
        super().__init__()
        self.tok = nn.Parameter(torch.zeros(1, 1, dm))
        self.pos = nn.Parameter(torch.randn(1, L, dm) * 0.02)
        self.tf = nn.TransformerEncoder(nn.TransformerEncoderLayer(dm, 4, 2 * dm, 0.0, batch_first=True,
                                                                   norm_first=True), 1, enable_nested_tensor=False)
        self.body = nn.Sequential(nn.LayerNorm(dm), nn.Linear(dm, dm), nn.GELU())
        self.last = nn.Linear(dm, dm)

    def forward(self, h, valid, hide):
        x = torch.where(hide.unsqueeze(-1), self.tok.expand_as(h), h) + self.pos[:, :h.size(1)]
        z = self.body(self.tf(x, src_key_padding_mask=~valid))
        return self.last(z), z


class Fine(nn.Module):
    """Step-k predictor of modality m from the aligned other modalities' step k."""

    def __init__(self, d_in, dm):
        super().__init__()
        self.f = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, 2 * dm), nn.GELU(), nn.Linear(2 * dm, dm))

    def forward(self, x):
        return self.f(x)


def _hide(valid, ratio, gen):
    hide = (torch.rand(valid.shape, generator=gen, device=valid.device) < ratio) & valid
    none = hide.sum(1) == 0
    if none.any():                                          # at least one hidden step per clip
        first = valid[none].float().argmax(1)
        hide[none.nonzero().squeeze(1), first] = True
    return hide


class Signature:
    def __init__(self, aligned, ratio=0.3, K=4, epochs=15, lr=1e-3, seed=0):
        """aligned: {m: [modalities whose step k describes the same instant / place as m's step k]}."""
        self.aligned, self.ratio, self.K, self.epochs, self.lr, self.seed = aligned, ratio, K, epochs, lr, seed

    # -------------------------------------------------------------- fit on clean train states
    def fit(self, H, Km):
        dev = RT.DEV
        torch.manual_seed(self.seed)
        self.var = {m: H[m][Km[m]].var(0).clamp(min=1e-4).to(dev) for m in BASE}
        self.intra, self.fine = {}, {}
        for m in BASE:
            B, L, dm = H[m].shape
            net = Intra(dm, L).to(dev)
            self._train(net, lambda idx: self._intra_loss(net, m, H, Km, idx, None)[0], B)
            self.intra[m] = net.eval()
            if self.aligned.get(m):
                f = Fine(dm * len(self.aligned[m]), dm).to(dev)
                self._train(f, lambda idx: self._fine_err(f, m, H, Km, idx).nanmean(), B)
                self.fine[m] = f.eval()
        return self

    def _train(self, net, loss_fn, B):
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=0.01)
        g = torch.Generator().manual_seed(self.seed)
        for ep in range(self.epochs):
            net.train()
            for idx in torch.randperm(B, generator=g).split(256):
                loss = loss_fn(idx)
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        net.eval()

    def _intra_loss(self, net, m, H, Km, idx, gen, grad=False):
        dev = RT.DEV
        h, valid = H[m][idx].to(dev), Km[m][idx].to(dev)
        hide = _hide(valid, self.ratio, gen)
        out, z = net(h, valid, hide)
        e = ((out - h) ** 2 / self.var[m])                                  # (B, L, dm)
        step = e.mean(-1).masked_fill(~hide, float('nan'))                  # per-step normalised error
        loss = step.nanmean()
        gnorm = None
        if grad:                                                            # N4: per-clip grad of last layer, closed form
            n = hide.sum(1).clamp(min=1).float().view(-1, 1, 1)
            r = (2 * (out - h) / self.var[m] / out.shape[-1]) * hide.unsqueeze(-1)
            G = torch.einsum('btd,btj->bdj', r, z) / n
            gnorm = G.flatten(1).norm(dim=1)
        return loss, step, gnorm

    def _fine_err(self, f, m, H, Km, idx):
        dev = RT.DEV
        x = torch.cat([H[k][idx].to(dev) for k in self.aligned[m]], -1)
        h = H[m][idx].to(dev)
        valid = Km[m][idx].to(dev)
        for k in self.aligned[m]:
            valid = valid & Km[k][idx].to(dev)
        e = ((f(x) - h) ** 2 / self.var[m]).mean(-1)
        return e.masked_fill(~valid, float('nan'))

    # -------------------------------------------------------------- raw scores for a set of states
    @torch.no_grad()
    def raw(self, H, Km):
        """-> per-clip scores {intra, fine, grad} (B, M) and per-step residuals {intra, fine}[m] (B, L)."""
        B = len(next(iter(H.values())))
        out = {k: torch.full((B, len(BASE)), float('nan')) for k in ('intra', 'fine', 'grad')}
        steps = {'intra': {}, 'fine': {}}
        for j, m in enumerate(BASE):
            acc, cnt, gs = 0, 0, 0
            for k in range(self.K):
                gen = torch.Generator(device=RT.DEV).manual_seed(1000 + k)
                st_all, g_all = [], []
                for idx in torch.arange(B).split(1024):
                    _, st, gn = self._intra_loss(self.intra[m], m, H, Km, idx, gen, grad=True)
                    st_all.append(st.cpu()); g_all.append(gn.cpu())
                st = torch.cat(st_all)
                acc = acc + torch.nan_to_num(st); cnt = cnt + (~torch.isnan(st)).float()
                gs = gs + torch.cat(g_all)
            s = acc / cnt.clamp(min=1)
            steps['intra'][m] = s.masked_fill(cnt == 0, float('nan'))
            out['intra'][:, j] = torch.nanmean(steps['intra'][m], 1)
            out['grad'][:, j] = gs / self.K
            if m in self.fine:
                fe = torch.cat([self._fine_err(self.fine[m], m, H, Km, idx).cpu() for idx in torch.arange(B).split(1024)])
                steps['fine'][m] = fe
                out['fine'][:, j] = torch.nanmean(fe, 1)
        return out, steps


# ----------------------------------------------------------------------------- standardisation (clean valid)
class TwoSided:
    """log-score z on clean clips; hi = clean 99th pct, lo = clean 1st pct (per modality)."""

    def fit(self, s):
        ls = torch.log(s.clamp(min=1e-8))
        self.mu, self.sd = torch.nanmean(ls, 0), torch.from_numpy(np.nanstd(ls.numpy(), 0)).float() + 1e-6
        z = (ls - self.mu) / self.sd
        zn = z.numpy()
        self.hi = torch.from_numpy(np.nanquantile(zn, 0.99, 0)).float().clamp(min=0.5)
        self.lo = torch.from_numpy(np.nanquantile(zn, 0.01, 0)).float().clamp(max=-0.5)
        return self

    def __call__(self, s):
        return (torch.log(s.clamp(min=1e-8)) - self.mu) / self.sd


class StepScale:
    """Per-modality clean mean of per-step residuals, so that clean steps average 1."""

    def fit(self, steps):
        self.c = {k: {m: float(torch.nanmean(v)) for m, v in d.items()} for k, d in steps.items()}
        return self

    def evidence(self, steps, two_sided=True):
        """-> n (B, M), sum of r (B, M) over intra + fine steps; intra r is folded exp(|log r|) when two_sided."""
        B = next(iter(steps['intra'].values())).shape[0]
        n, S = torch.zeros(B, len(BASE)), torch.zeros(B, len(BASE))
        for j, m in enumerate(BASE):
            for k in ('intra', 'fine'):
                if m not in steps[k]:
                    continue
                r = steps[k][m] / self.c[k][m]
                if k == 'intra' and two_sided:
                    r = torch.exp(torch.log(r.clamp(min=1e-6)).abs())
                ok = ~torch.isnan(r)
                n[:, j] += ok.sum(1)
                S[:, j] += torch.nan_to_num(r).sum(1)
        return n, S


def n2_weights(n, S, a0, rho):
    lam = (a0 + rho * n / 2) / (a0 + rho * S / 2)
    return lam.clamp(max=1.0)


def classify(z, std):
    """Fault type of each (clip, modality) from the signature: 0 none, 1 noise, 2 dead, 3 cross-only (swap/conflict)."""
    zi, ci_hi, ci_lo = z['intra'], std['intra'].hi, std['intra'].lo
    cross = torch.zeros_like(zi, dtype=torch.bool)
    for k in ('fine', 'coarse'):
        if k in z:
            zk = torch.nan_to_num(z[k], nan=-1e9)
            cross |= zk > std[k].hi
    t = torch.zeros_like(zi, dtype=torch.long)
    t[cross] = 3
    t[zi > ci_hi] = 1
    t[zi < ci_lo] = 2
    return t
