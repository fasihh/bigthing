# %% [markdown]
# # 18 · Part II pilot on SEN12MS-CR: real cloud damage
#
# **Data.** SEN12MS-CR (Ebel et al., 2020), Hugging Face copy `mespinosami/sen12mscr`: co-registered 256 x 256 patches
# with a Sentinel-1 radar image, a cloud-free Sentinel-2 optical image and a cloudy Sentinel-2 image of the same place.
# Three sensors: the optical image and the two radar channels, each as DINOv2-small patch tokens (7 x 7 grid + CLS);
# token k of every sensor covers the same ground. Radar sees through clouds, so clouds damage only the optical sensor.
#
# **Task.** Predict the patch's mean excess-green index (vegetation) from the sensors. Trained and tuned on cloud-free
# patches only; the cloudy optical images are used only at test, as natural, unsimulated damage (`clouds`), with the
# cloud fraction of each patch as its severity.
#
# **Methods:** as notebook 17 (poe, parity|temper, intra|temper, grad|temper, sig|temper, n2, n2+parity, oracle).
#
# Turn on **Internet** and a **GPU**. The first run downloads ~5 GB of Parquet shards (deleted after encoding) and
# builds `sen12_compact.npz`.

# %% [include] _setup.py

# %%
import glob
from fusionlab import config, data, pretrain, sen12, sigpilot
from fusionlab.runtime import BASE

cfg = config.load_config(os.path.join(CONFIGS, '18_sen12.yaml'))
os.makedirs(cfg['out_dir'], exist_ok=True)
hits = glob.glob('/kaggle/input/**/' + sen12.COMPACT, recursive=True) + glob.glob(os.path.join(cfg['out_dir'], sen12.COMPACT))
path = hits[0] if hits else sen12.build_sen12(os.path.join(cfg['out_dir'], sen12.COMPACT), cfg['n_train_shards'],
                                              n_test_shards=cfg['n_test_shards'])
data.load_npz(cfg, path)

# %% [markdown]
# ## Stage 1 and the pilot (natural damage = cloudy optical image)

# %%
for obj in cfg['objectives']:
    for seed in cfg['seeds']:
        pretrain.pretrain_or_load(obj, BASE, 'sen12', seed, cfg)
sigpilot.run('sen12', cfg, 'sen12', cfg['objectives'], aligned={'t': ['a', 'v'], 'a': ['t', 'v'], 'v': ['t', 'a']},
             natural=('clouds', {'t': 'test_cloudy'}))
