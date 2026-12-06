# %% [markdown]
# # 17 · Part II pilot on MUStARD++: can the experts tell damage from genuine conflict?
#
# **Data.** MUStARD++ (Ray et al., LREC 2022): 1,201 TV-show utterances, half of them sarcastic, with text, speech
# and video, rated for valence and arousal (1-9). Videos come from the authors' public Google Drive, annotations from
# their GitHub. Frozen encoders: MiniLM (text tokens), wav2vec2-base (speech, 16 time bins), DINOv2-small (one frame
# per time bin). Speech and video share the time bins, so their step k covers the same instant.
#
# **Task.** Predict valence. Label-free stage 1 uses the training utterances plus their scenes' context videos.
#
# **Methods (all on frozen experts, no labels and no real corruptions used for fitting):**
#
# | Name | What it is |
# | --- | --- |
# | poe | product of experts (Part I) |
# | parity\|temper | notebook 16's learned parity check, precision tempered |
# | intra\|temper | N1 intra-modal residual (two-sided) |
# | grad\|temper | N4 JEPA test-time probe |
# | sig\|temper | N1 full signature (intra, fine, coarse) |
# | n2, n2+parity | N2 innovation-driven precision (per-clip Gamma posterior), alone and with the parity check |
# | oracle | drops the truly damaged modality (upper bound) |
#
# **Conflict check.** On clean test clips: do the signature channels rise on sarcastic utterances, and is it the
# cross-modal channels (conflict) rather than the intra-modal one (damage)?
#
# Turn on **Internet** and a **GPU**. The first run downloads ~2,400 videos and builds `mustardpp_compact.npz`
# (save the output as a dataset to skip that next time).

# %% [include] _setup.py

# %%
import glob
from fusionlab import config, data, mustardpp, pretrain, sigpilot
from fusionlab.runtime import BASE

cfg = config.load_config(os.path.join(CONFIGS, '17_mustardpp.yaml'))
os.makedirs(cfg['out_dir'], exist_ok=True)
hits = glob.glob('/kaggle/input/**/' + mustardpp.COMPACT, recursive=True) + \
    glob.glob(os.path.join(cfg['out_dir'], mustardpp.COMPACT))
path = hits[0] if hits else mustardpp.build_mustardpp(os.path.join(cfg['out_dir'], mustardpp.COMPACT))
arrs = data.load_compact(path)
print('meta:', {k: float(v) for k, v in arrs.pop('meta', {}).items()})

# %% [markdown]
# ## Stage 1: label-free experts on the pretraining clips

# %%
data.attach_arrays(cfg, {'train': arrs['pre'], 'valid': arrs['valid'], 'test': arrs['test']})
for obj in cfg['objectives']:
    for seed in cfg['seeds']:
        pretrain.pretrain_or_load(obj, BASE, 'mpp', seed, cfg)

# %% [markdown]
# ## Pilot: detectors, fault types, fusion, conflict

# %%
data.attach_arrays(cfg, {s: arrs[s] for s in ('train', 'valid', 'test')})
sigpilot.run('mustardpp', cfg, 'mpp', cfg['objectives'], aligned={'a': ['v'], 'v': ['a']}, conflict=True)
