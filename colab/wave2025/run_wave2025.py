"""IJCAI 2027 Frontier 2024-2025 Benchmark Runner (`MART`, `NMRF`, `Resonance`, `MoFlow`, `PPT`).

Evaluates on ETH/UCY (`eth, hotel, univ, zara1, zara2`; `PPT` on the 4 released splits `hotel..zara2`):
  1. Idea-1 Spatial Locality Audit (single-pedestrian removal on N>=3 scenes: Near <2m, Far >5m, Far/Near, Max >3m, distance curve).
  2. Universal Input Wrapper (`raw` vs `rad3` Static-3m vs `cone` Kinematic TTC-Cone) + Exact Perm & Outside-Cone Invariance checks.
  3. Universal Output Interface (`TTC-OSC` & Anchor-Preserving `TTC-OSC-Anchor` + `JADE` Oracle/Blind bounds) without retraining.
"""
import argparse, os, sys, glob, json, math, time, types, random, re, warnings
warnings.filterwarnings('ignore', category=SyntaxWarning)
import yaml
import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import linear_sum_assignment

HERE = os.path.dirname(os.path.abspath(__file__))
UNIV = os.path.normpath(os.path.join(HERE, '..', 'universal'))
if os.path.isdir(UNIV):
    sys.path.insert(0, UNIV)
from wrap_utils import (detect_groups_np, cone_mask_np, ego_indices, ttc_osc_costs,
                        eval_coupling, assign_seq, solve_ttc_osc, jade_for_sigma, oracle_jade_bounds)

ALL_DS = ['eth', 'hotel', 'univ', 'zara1', 'zara2']
D_BINS = [0.0, 1.0, 2.0, 3.0, 5.0, 10.0, np.inf]
V_BINS = [0.0, 0.05, 0.1, 0.2, 0.4, np.inf]
MODELS_ALL = ['Resonance', 'MoFlow', 'NMRF', 'MART', 'PPT']

META_INFO = {
    'Resonance': ('Spectral Co-Vibration (ICCV 2025)', True),
    'MoFlow': ('Flow Matching (CVPR 2025)', True),
    'NMRF': ('Neural MRF (ICLR 2025)', True),
    'MART': ('Hypergraph Transformer (ECCV 2024)', True),
    'PPT': ('Progressive Pretext Transformer (ECCV 2024)', True),
}


def install_strict_import_sandbox(allowed_roots):
    """Block every site-packages import except stdlib + {torch, numpy, scipy, yaml} so local tests catch 100% of Kaggle missing-package errors."""
    import importlib.abc
    allowed_top = set(sys.stdlib_module_names) | {'torch', 'numpy', 'scipy', 'yaml', 'wrap_utils', '__main__', '_virtualenv'}

    class _StrictSandboxFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            top = fullname.split('.')[0]
            if top in allowed_top or fullname in sys.modules or top in sys.modules:
                return None
            # Allow local modules inside the active repository or our colab folder
            search_dirs = [os.getcwd(), HERE, UNIV, *[os.path.abspath(r) for r in allowed_roots]]
            for d in search_dirs:
                if (os.path.isfile(os.path.join(d, top + '.py'))
                        or os.path.isdir(os.path.join(d, top))):
                    return None
            raise ModuleNotFoundError(f"[STRICT-SANDBOX] Blocked non-whitelisted external import: '{fullname}'")

    sys.meta_path.insert(0, _StrictSandboxFinder())


def install_shims(force_all=False):
    """Minimal zero-dependency shims for optional logging/config/plotting/git packages missing on clean runtimes."""
    if not torch.cuda.is_available():
        torch.Tensor.cuda = lambda self, *a, **k: self
        torch.nn.Module.cuda = lambda self, *a, **k: self
    def _need(name):
        if force_all:
            return True
        try:
            __import__(name)
            return False
        except ImportError:
            return True

    for modn in ('tensorboard', 'torch.utils.tensorboard', 'torch.utils.tensorboard.writer', 'tensorboardX'):
        if modn not in sys.modules:
            m = types.ModuleType(modn)
            m.SummaryWriter = lambda *a, **k: None
            sys.modules[modn] = m

    if _need('git'):
        gm = types.ModuleType('git')
        gm.Repo = lambda *a, **k: None
        sys.modules['git'] = gm

    if _need('tqdm'):
        tm = types.ModuleType('tqdm')
        tma = types.ModuleType('tqdm.auto')
        _tqdm_fn = lambda it=None, *a, **k: it
        tm.tqdm = _tqdm_fn
        tma.tqdm = _tqdm_fn
        tm.auto = tma
        sys.modules['tqdm'] = tm
        sys.modules['tqdm.auto'] = tma

    if _need('matplotlib'):
        mm = types.ModuleType('matplotlib')
        mm.use = lambda *a, **k: None
        mp = types.ModuleType('matplotlib.pyplot')
        mm.pyplot = mp
        sys.modules['matplotlib'] = mm
        sys.modules['matplotlib.pyplot'] = mp

    for opt_mod in ('cv2', 'seaborn'):
        if _need(opt_mod):
            sys.modules[opt_mod] = types.ModuleType(opt_mod)

    if _need('box'):
        bm = types.ModuleType('box')
        class Box(dict):
            __getattr__ = dict.get
            def __setattr__(self, k, v): self[k] = v
        bm.Box = Box
        sys.modules['box'] = bm
    if _need('easydict'):
        class EasyDict(dict):
            def __init__(self, d=None, **kw):
                super().__init__()
                for k, v in (d or {}).items():
                    self[k] = EasyDict(v) if isinstance(v, dict) else v
                for k, v in kw.items():
                    self[k] = EasyDict(v) if isinstance(v, dict) else v
            __getattr__ = dict.get
            def __setattr__(self, k, v):
                self[k] = EasyDict(v) if isinstance(v, dict) else v
        ed = types.ModuleType('easydict')
        ed.EasyDict = EasyDict
        sys.modules['easydict'] = ed
    if _need('einops'):
        em = types.ModuleType('einops')
        def _toks(side):
            return [t.strip() for t in re.findall(r'\([^)]*\)|[A-Za-z0-9_]+', side)]
        def rearrange(x, pat, **kw):
            lhs, rhs = [s.strip() for s in pat.split('->')]
            lt, rt = _toks(lhs), _toks(rhs)
            sizes, pre = dict(kw), []
            for i, t in enumerate(lt):
                if t.startswith('('):
                    sub = t[1:-1].split()
                    known = {s: sizes[s] for s in sub if s in sizes}
                    rem = x.shape[i] // int(np.prod(list(known.values()))) if known else x.shape[i]
                    for s in sub:
                        if s not in sizes:
                            sizes[s] = rem
                    pre.extend(sub)
                else:
                    sizes[t] = x.shape[i]; pre.append(t)
            if len(pre) != x.ndim:
                x = x.reshape([sizes[s] for s in pre])
            perm, out_sh = [], []
            for t in rt:
                if t == '1':
                    out_sh.append(1)
                elif t.startswith('('):
                    sub = t[1:-1].split()
                    perm.extend([pre.index(s) for s in sub])
                    out_sh.append(int(np.prod([sizes[s] for s in sub])))
                else:
                    perm.append(pre.index(t)); out_sh.append(sizes[t])
            if perm != list(range(len(pre))):
                x = x.permute(*perm).contiguous()
            return x.reshape(out_sh)
        def repeat(x, pat, **kw):
            lhs, rhs = [s.strip() for s in pat.split('->')]
            lt, rt = _toks(lhs), _toks(rhs)
            sizes, pre = dict(kw), []
            for i, t in enumerate(lt):
                if t == '()':
                    pre.append('_one_'); sizes['_one_'] = x.shape[i]
                else:
                    pre.append(t); sizes[t] = x.shape[i]
            flat_r = []
            for t in rt:
                flat_r.extend(t[1:-1].split() if t.startswith('(') else [t])
            new_axes = [s for s in flat_r if s not in pre]
            x = x.reshape(list(x.shape) + [1] * len(new_axes))
            cur = pre + new_axes
            x = x.expand(*[sizes[s] if s != '_one_' else 1 for s in cur])
            if '_one_' in cur and '_one_' not in flat_r:
                idx = cur.index('_one_'); x = x.squeeze(idx); cur.pop(idx)
            x = x.permute(*[cur.index(s) for s in flat_r]).contiguous()
            out_sh = [int(np.prod([sizes[s] for s in t[1:-1].split()])) if t.startswith('(') else sizes[t] for t in rt]
            return x.reshape(out_sh)
        em.rearrange = rearrange
        em.repeat = repeat
        em.reduce = lambda x, *a, **k: x
        sys.modules['einops'] = em


def keyed_randn(obs_np, tail_shape, call_id=0):
    """Vectorized SplitMix64 + Box-Muller standard normal N(0,1) keyed strictly on each row's (8,2) trajectory in mm.
    Zero Python loops: 50,000 trajectories in ~2 ms, bit-for-bit order-invariant across any batching/sub-scene."""
    B = len(obs_np)
    D = int(np.prod(tail_shape))
    D_even = D + (D % 2)
    mm = np.round(obs_np.reshape(B, -1) * 1000.0).astype(np.int64).view(np.uint64)
    with np.errstate(over='ignore'):
        seed0 = (0x9e3779b97f4a7c15 ^ ((call_id * 0x517cc1b727220a95) & 0xffffffffffffffff)) & 0xffffffffffffffff
        h = np.full((B, 1), np.uint64(seed0), dtype=np.uint64)
        for c in range(mm.shape[1]):
            h ^= mm[:, c:c + 1]
            h *= np.uint64(0xbf58476d1ce4e5b9)
            h ^= (h >> np.uint64(31))
        idx = np.arange(D_even, dtype=np.uint64)[None, :]
        z = h + idx * np.uint64(0x9e3779b97f4a7c15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xbf58476d1ce4e5b9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94d049bb133111eb)
        z = z ^ (z >> np.uint64(31))
    u = ((z >> np.uint64(11)).astype(np.float64) + 0.5) * (1.0 / (1 << 53))
    u1 = np.clip(u[:, 0::2], 1e-12, 1.0 - 1e-12)
    u2 = u[:, 1::2]
    r = np.sqrt(-2.0 * np.log(u1))
    th = (2.0 * math.pi) * u2
    out = np.empty((B, D_even), dtype=np.float32)
    out[:, 0::2] = (r * np.cos(th)).astype(np.float32)
    out[:, 1::2] = (r * np.sin(th)).astype(np.float32)
    return torch.from_numpy(out[:, :D].reshape(B, *tail_shape))


def clean_repo_modules(repo_paths):
    prefixes = ('models', 'utils', 'trainer', 'data', 'loaders', 'qpid', 'resonance', 'cfg')
    for k in list(sys.modules.keys()):
        if k in prefixes or any(k.startswith(p + '.') for p in prefixes):
            del sys.modules[k]
    sys.path[:] = [p for p in sys.path if not any(os.path.abspath(p).startswith(os.path.abspath(rp)) for rp in repo_paths)]


def load_eth_ucy_scenes(eth_root, ds, max_scenes=0):
    """Standard Social-GAN / Social-STGCNN sliding-window reader (obs=8, pred=12, skip=1) -> list of (obs (N,8,2), gt (N,12,2)), file_mean (2,)."""
    tdir = os.path.join(eth_root, ds, 'test')
    files = sorted(glob.glob(os.path.join(tdir, '*.txt')))
    assert files, f'No test txt files in {tdir}'
    scenes, raw_xy = [], []
    for path in files:
        rows = []
        with open(path, 'r', encoding='utf-8', errors='ignore') as f:
            for line in f:
                parts = line.strip().replace('\t', ' ').split()
                if len(parts) >= 4:
                    rows.append([float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3])])
        data = np.asarray(rows, dtype=np.float64)
        raw_xy.append(data[:, 2:4])
        frames = np.unique(data[:, 0]).tolist()
        fdata = [data[data[:, 0] == fr] for fr in frames]
        seq_len = 20
        for idx in range(0, len(frames) - seq_len + 1):
            sub = np.concatenate(fdata[idx:idx + seq_len], axis=0)
            pids = np.unique(sub[:, 1])
            ped_trajs = []
            for pid in pids:
                ps = sub[sub[:, 1] == pid]
                if len(ps) != seq_len:
                    continue
                # Verify contiguous frames within window
                p0 = frames.index(ps[0, 0]) - idx
                p1 = frames.index(ps[-1, 0]) - idx + 1
                if p1 - p0 != seq_len:
                    continue
                ped_trajs.append(ps[:, 2:4])
            if len(ped_trajs) > 1:
                arr = np.stack(ped_trajs, axis=0).astype(np.float32)  # (N, 20, 2), matches TrajectoryDataset(min_ped=1)
                scenes.append((torch.from_numpy(arr[:, :8, :]).contiguous(),
                               torch.from_numpy(arr[:, 8:, :]).contiguous()))
                if max_scenes and len(scenes) >= max_scenes:
                    break
        if max_scenes and len(scenes) >= max_scenes:
            break
    all_xy = np.concatenate(raw_xy, axis=0)
    fmean = all_xy.mean(axis=0).astype(np.float32)
    return scenes, fmean


def solve_ttc_osc_anchor(C, excl, eps_anchor=1e-3, sweeps=2):
    """Anchor-preserving TTC-OSC: adds tiny unary tie-breaker eps * 1[sample_r != slot_s] so shared-anchor/head slots stay aligned when collision-free."""
    N, K = C.shape[:2]
    eye_pen = eps_anchor * (1.0 - np.eye(K, dtype=np.float64))
    sigma = torch.arange(K, dtype=torch.long).repeat(N, 1)
    for i in range(1, N):
        others = torch.tensor([j for j in range(i) if not excl[i, j]], dtype=torch.long)
        if len(others) == 0:
            continue
        mat = torch.gather(C[i][:, others], 2, sigma[others][None].expand(K, -1, -1)).sum(1).numpy() + eye_pen
        r, cidx = linear_sum_assignment(mat, maximize=False)
        sigma[i, torch.from_numpy(cidx)] = torch.from_numpy(r)
    if sweeps <= 1 or N < 2:
        return sigma

    def _obj(sig):
        ia, ja = torch.arange(N)[:, None, None], torch.arange(N)[None, :, None]
        c = C[ia, sig[:, None, :], ja, sig[None, :, :]]
        mask = (~excl) & torch.triu(torch.ones((N, N), dtype=torch.bool), diagonal=1)
        pair_c = float(c[mask].sum().item() / K) if mask.any() else 0.0
        anch_c = float(eps_anchor * (sig != torch.arange(K)[None, :]).float().sum().item() / K)
        return pair_c + anch_c

    cur = _obj(sigma)
    for _ in range(sweeps - 1):
        improved = False
        for i in range(N):
            others = torch.tensor([j for j in range(N) if j != i and not excl[i, j]], dtype=torch.long)
            if len(others) == 0:
                continue
            mat = torch.gather(C[i][:, others], 2, sigma[others][None].expand(K, -1, -1)).sum(1).numpy() + eye_pen
            r, cidx = linear_sum_assignment(mat, maximize=False)
            cand = sigma.clone()
            cand[i, torch.from_numpy(cidx)] = torch.from_numpy(r)
            cc = _obj(cand)
            if cc + 1e-8 < cur:
                sigma, cur, improved = cand, cc, True
        if not improved:
            break
    return sigma


# ==============================================================================
# Model Runners: build_runner(model_name, ds, repos_dir, fmean, device)
# Each returns predictor object with:
#   .available: bool
#   .ego_only: bool
#   .predict_scenes(scenes_obs_list, mode='raw') -> list of samples (K=20, N, 12, 2) CPU float32
# ==============================================================================

class ResonanceRunner:
    ego_only = False
    def __init__(self, ds, repos_dir, fmean, device):
        p = os.path.abspath(os.path.join(repos_dir, 'Resonance_ICCV2025'))
        wmap = {'eth': 'reeth', 'hotel': 'rehotel', 'univ': 'reuniv13', 'zara1': 'rezara1', 'zara2': 'rezara2', 'sdd': 'resdd'}
        wdir = os.path.join(p, 'weights', wmap[ds])
        self.available = os.path.isdir(wdir)
        if not self.available:
            return
        os.chdir(p); sys.path.insert(0, p)
        os.makedirs('dataset_configs', exist_ok=True)
        from qpid.utils import INIT_POSITION
        import resonance  # noqa: F401
        from resonance.model import ResonanceStructure
        self.INIT_POSITION = INIT_POSITION
        self.swap = ds in ('univ', 'zara1', 'zara2', 'sdd')  # SDD annotations store row before column.
        gpu = '0' if str(device).startswith('cuda') else '-1'
        st = ResonanceStructure(['main.py', '--load', f'./weights/{wmap[ds]}', '--gpu', gpu])
        st.create_model(); st.model.to(st.device); st.model.load(st.args.load, device=st.device_cpu); st.model.eval()
        self.st = st
        self.max_ag = st.args.max_agents

    @torch.no_grad()
    def predict_scenes(self, obs_list, mode='raw'):
        if not obs_list:
            return []
        egos, neis, counts = [], [], []
        for obs in obs_list:
            n = len(obs)
            counts.append(n)
            o = obs[..., [1, 0]] if self.swap else obs
            xn = torch.full((n, self.max_ag, 8, 2), self.INIT_POSITION, dtype=torch.float32)
            idx_lists = ([[i] + [j for j in range(n) if j != i] for i in range(n)]
                         if mode == 'raw' else ego_indices(obs.numpy(), mode))
            for i, idx in enumerate(idx_lists):
                sub = idx[:self.max_ag]
                xn[i, :len(sub)] = o[sub] - o[i, -1:, :]
            egos.append(o); neis.append(xn)
        E = torch.cat(egos, 0)
        N = torch.cat(neis, 0)
        obs_orig_all = torch.cat(obs_list, 0).numpy()
        orig_normal = torch.normal
        outs = []
        try:
            for a in range(0, len(E), 1024):
                sub_obs_np = obs_orig_all[a:a + 1024]
                call_idx = [0]
                def _keyed_normal(mean=0, std=1, *, size=None, **kw):
                    c = call_idx[0]; call_idx[0] += 1
                    assert size is not None and size[0] == len(sub_obs_np), (size, len(sub_obs_np))
                    return keyed_randn(sub_obs_np, tuple(size[1:]), call_id=c) * std + mean
                torch.normal = _keyed_normal
                pr = self.st.model.implement([E[a:a + 1024].to(self.st.device),
                                              N[a:a + 1024].to(self.st.device)], training=False)[0].cpu()  # (B, 20, 12, 2)
                if self.swap:
                    pr = pr[..., [1, 0]]
                outs.append(pr)
        finally:
            torch.normal = orig_normal
        P = torch.cat(outs, 0)  # (sum_N, 20, 12, 2)
        res, off = [], 0
        for c in counts:
            res.append(P[off:off + c].permute(1, 0, 2, 3).contiguous())  # (20, N, 12, 2)
            off += c
        return res


class PPTRunner:
    ego_only = True
    def __init__(self, ds, repos_dir, fmean, device):
        p = os.path.abspath(os.path.join(repos_dir, 'PPT_ECCV2024'))
        ck_map = {
            'sdd': ('model_ALL.ckpt', False),
            'eth': ('model_eth_res.ckpt', True),
            'hotel': ('model_hotel_res.ckpt', True),
            'univ': ('model_univ.ckpt', False),
            'zara1': ('model_zara1.ckpt', False),
            'zara2': ('model_zara2.ckpt', False),
        }
        if ds not in ck_map:
            self.available = False
            return
        ck_name, self.use_res_ramp = ck_map[ds]
        ck_path = os.path.join(p, 'training', 'Pretrained_Models', 'SDD' if ds == 'sdd' else 'ETH_UCY', ck_name)
        self.available = os.path.isfile(ck_path)
        if not self.available:
            return
        os.chdir(p); sys.path.insert(0, p)
        from models.model_test_trajectory import Final_Model
        class _Cfg:
            cuda = (device == 'cuda')
            past_len = 8; future_len = 12; mode = 'ALL'
        pre = torch.load(ck_path, map_location='cpu', weights_only=False).to(device)
        for m in pre.modules():
            if isinstance(m, nn.GELU) and not hasattr(m, 'approximate'):
                m.approximate = 'none'
        net = Final_Model(_Cfg(), pre).to(device).eval()
        for m in net.modules():
            if isinstance(m, nn.GELU) and not hasattr(m, 'approximate'):
                m.approximate = 'none'
        self.net = net
        self.device = device

    @torch.no_grad()
    def predict_scenes(self, obs_list, mode='raw'):
        if not obs_list:
            return []
        counts = [len(o) for o in obs_list]
        O = torch.cat(obs_list, 0)
        outs = []
        ramp = torch.arange(1, 12, device=self.device, dtype=torch.float32).view(1, 1, 11, 1) / 12.0
        for a in range(0, len(O), 512):
            ob = O[a:a + 512]
            past = (ob - ob[:, 7:8]).to(self.device)
            out = self.net(past, None, None, None)  # (B, 20, 12, 2)
            if self.use_res_ramp:
                ps = self.net.Traj_encoder(past)
                dtok = self.net.rand_token.expand(past.size(0), -1, -1)
                feat = self.net.AR_Model(torch.cat((ps, self.net.des_encoder(dtok)), dim=1))
                dpred = self.net.predictor_Des(feat[:, -1]).view(past.size(0), 20, 1, 2)
                out = out.clone()
                out[:, :, :11, :] = out[:, :, :11, :] + dpred * ramp
            outs.append(out.cpu() + ob[:, None, 7:8])
        P = torch.cat(outs, 0)
        res, off = [], 0
        for c in counts:
            res.append(P[off:off + c].permute(1, 0, 2, 3).contiguous())
            off += c
        return res


# Float32 extrema from the original public training data with rotate_time_frame=6.
# Values are ordered as future min/max and past min/max.
MOFLOW_ETH_STATS = {
    'eth': (-10.052495956420898, 7.446029186248779, -18.338932037353516, 18.866235733032227),
    'hotel': (-11.535706520080566, 7.446029186248779, -18.338932037353516, 18.866235733032227),
    'univ': (-11.535706520080566, 6.919808387756348, -15.342966079711914, 17.954544067382812),
}
MOFLOW_ETH_STATS['zara1'] = MOFLOW_ETH_STATS['zara2'] = MOFLOW_ETH_STATS['hotel']


class MoFlowRunner:
    ego_only = True
    def __init__(self, ds, repos_dir, fmean, device):
        p = os.path.abspath(os.path.join(repos_dir, 'MoFlow_CVPR2025'))
        ck_path = os.path.join(p, 'pretrained_hf', 'eth_ucy', 'moflow', ds, 'checkpoint_best.pt')
        yml_path = os.path.join(p, 'pretrained_hf', 'eth_ucy', 'moflow', ds, 'cor_fm.yml')
        if ds == 'sdd':
            folder = os.path.join(p, 'pretrained_hf', 'sdd', 'moflow')
            ck_path, yml_path = os.path.join(folder,'checkpoint_best.pt'), os.path.join(folder,'cor_fm.yml')
        self.available = os.path.isfile(ck_path) and os.path.isfile(yml_path)
        if not self.available:
            return
        os.chdir(p); sys.path.insert(0, p)
        from utils.config import Config
        from utils.normalization import normalize_min_max, unnormalize_min_max
        from models.backbone_eth_ucy import ETHMotionTransformer
        from models.flow_matching import FlowMatcher
        self.norm = normalize_min_max
        self.unnorm = unnormalize_min_max
        cfg = Config(yml_path, '', train_mode=False)
        cfg.device = device
        if ds == 'sdd':
            from data.dataloader_sdd import SDDDataset
            _ = SDDDataset(cfg, training=True, data_dir='./data/sdd', rotate_time_frame=6)
        else:
            cfg.agents = cfg.MODEL.CONTEXT_ENCODER.AGENTS = 1
            cfg.fut_traj_min, cfg.fut_traj_max, cfg.past_traj_min, cfg.past_traj_max = MOFLOW_ETH_STATS[ds]
        class _Log:
            def info(self, *a, **k): pass
        backbone = ETHMotionTransformer(cfg.MODEL, _Log(), cfg).to(device)
        fm = FlowMatcher(cfg, backbone, _Log()).to(device)
        ck = torch.load(ck_path, map_location=device, weights_only=False)
        fm.load_state_dict(ck['model']); fm.eval()
        self.fm = fm; self.cfg = cfg; self.device = device

    @torch.no_grad()
    def predict_scenes(self, obs_list, mode='raw'):
        if not obs_list:
            return []
        counts = [len(o) for o in obs_list]
        O = torch.cat(obs_list, 0)
        Z0 = keyed_randn(O.numpy(), (1, 1, self.cfg.MODEL.MODEL_OUT_DIM), call_id=77).expand(-1, 20, 1, -1).contiguous()

        outs = []
        dt = 1.0 / self.fm.sampling_steps
        t_ls = dt * np.arange(self.fm.sampling_steps)
        for a in range(0, len(O), 512):
            ob = O[a:a + 512]
            pa = ob[:, None, :, :].to(self.device)
            ip = pa[:, :, -1:]
            pr = (pa - ip).contiguous()
            pdiff = pr[:, 0, 6]
            th = torch.atan(pdiff[:, 1] / (pdiff[:, 0] + 1e-5))
            th = torch.where(pdiff[:, 0] < 0, th + math.pi, th)
            R = torch.zeros((len(ob), 2, 2), device=self.device)
            R[:, 0, 0], R[:, 0, 1], R[:, 1, 0], R[:, 1, 1] = torch.cos(th), torch.sin(th), -torch.sin(th), torch.cos(th)
            pr_r = torch.matmul(R, pr[:, 0].transpose(1, 2)).transpose(1, 2)[:, None]
            pa_r = torch.matmul(R, pa[:, 0].transpose(1, 2)).transpose(1, 2)[:, None]
            pv_r = torch.cat([pr_r[:, :, 1:] - pr_r[:, :, :-1], torch.zeros_like(pr_r[:, :, -1:])], dim=2)
            p_orig = torch.cat([pa_r, pr_r, pv_r], dim=-1).contiguous()
            p_in = self.norm(p_orig, self.cfg.past_traj_min, self.cfg.past_traj_max, -1, 1).contiguous()
            d = {'batch_size': torch.tensor(len(ob), device=self.device),
                 'past_traj': p_in, 'past_traj_original_scale': p_orig,
                 'fut_traj': torch.zeros((len(ob), 1, 12, 2), device=self.device)}
            yt = Z0[a:a + 512].to(self.device)
            for cur_t in t_ls:
                yt, _, _ = self.fm.bwd_sample_t(yt, float(cur_t), float(dt), d, False)
            pt = self.unnorm(yt[:, :, 0].view(len(ob), 20, 12, 2), self.cfg.fut_traj_min, self.cfg.fut_traj_max, -1, 1)
            pw = torch.matmul(pt, R[:, None]) + ip[:, 0].unsqueeze(1)
            outs.append(pw.cpu())
        P = torch.cat(outs, 0)
        res, off = [], 0
        for c in counts:
            res.append(P[off:off + c].permute(1, 0, 2, 3).contiguous())
            off += c
        return res


class MARTRunner:
    ego_only = False
    def __init__(self, ds, repos_dir, fmean, device):
        p = os.path.abspath(os.path.join(repos_dir, 'MART_ECCV2024'))
        tag = 'mart_sdd_reproduce' if ds == 'sdd' else 'mart_eth_reproduce'
        ck_path = os.path.join(p, 'checkpoints', tag, f'{ds}_ckpt_best.pth')
        self.available = os.path.isfile(ck_path)
        if not self.available:
            return
        os.chdir(p); sys.path.insert(0, p)
        from utils import load_config
        from models.mart import MART
        opts = load_config(f'configs/{tag}.yaml')
        net = MART(opts).to(device)
        ck = torch.load(ck_path, map_location=device, weights_only=False)
        net.load_state_dict(ck['state_dict'], strict=True); net.eval()
        self.net = net; self.opts = opts; self.device = device

    def _run_grouped(self, sub_scenes):
        """Batch sub-scenes of identical agent count M together (up to B=128) for 50x faster exact GPU inference."""
        by_m = {}
        for idx_s, sc in enumerate(sub_scenes):
            by_m.setdefault(len(sc), []).append((idx_s, sc))
        out_all = [None] * len(sub_scenes)
        for m, items in by_m.items():
            for a in range(0, len(items), 128):
                chunk = items[a:a + 128]
                xa = torch.stack([sc for _, sc in chunk], 0).to(self.device)  # (B, M, 8, 2)
                xr = torch.zeros_like(xa)
                xr[:, :, 1:] = xa[:, :, 1:] - xa[:, :, :-1]
                xr[:, :, 0] = xr[:, :, 1]
                yp = self.net(xa, xr)  # (B, M, 20, 12, 2)
                if self.opts.pred_rel:
                    yp = torch.cumsum(yp, dim=3) + xa[:, :, [-1]].unsqueeze(2)
                yp = yp.cpu()
                for b_i, (orig_idx, _) in enumerate(chunk):
                    out_all[orig_idx] = yp[b_i]  # (M, 20, 12, 2)
        return out_all

    @torch.no_grad()
    def predict_scenes(self, obs_list, mode='raw'):
        if not obs_list:
            return []
        if mode == 'raw':
            preds = self._run_grouped(obs_list)
            return [p.permute(1, 0, 2, 3).contiguous() for p in preds]
        # Ego-subscene wrapper ('rad3', 'cone', 'inf')
        flat_subs, map_back = [], []
        for s_i, obs in enumerate(obs_list):
            idxs = ego_indices(obs.numpy(), mode)
            map_back.append((len(flat_subs), len(idxs)))
            for idx in idxs:
                flat_subs.append(obs[idx])
        sub_preds = self._run_grouped(flat_subs)
        res = []
        for start, n in map_back:
            ego_p = torch.stack([sub_preds[start + i][0] for i in range(n)], 0)  # (N, 20, 12, 2)
            res.append(ego_p.permute(1, 0, 2, 3).contiguous())
        return res


class NMRFRunner:
    ego_only = False
    def __init__(self, ds, repos_dir, fmean, device, native_cone=False):
        p = os.path.abspath(os.path.join(repos_dir, 'NMRF_ICLR2025'))
        cks = sorted(glob.glob(os.path.join(p, 'results', ds, 'default', 'model_*.p')))
        self.available = bool(cks)
        if not self.available:
            return
        os.chdir(p); sys.path.insert(0, p)
        from models.model_mrf_stride_sample import MRF_CVAE
        hc = yaml.safe_load(open(os.path.join(p, 'cfg', f'{ds}.yaml')))
        mrf = MRF_CVAE(fut_step=12, z_dim=hc['z_dim'], f2_dim=hc['f2_dim'],
                       sigma1=1., sigma2=1., stride=hc['stride'], N=20).to(device)
        mrf.load_state_dict(torch.load(cks[-1], map_location=device, weights_only=False)); mrf.eval()
        self.mrf = mrf
        self.fmean = torch.tensor(fmean, dtype=torch.float32, device=device)[None, None, :]
        self.device = device
        self.native_cone = native_cone

    def _run_batched_subscenes(self, sub_scenes, mask_mode='raw_3m', zero_abs_around_ego=False):
        """Group sub-scenes by uniform agent count M (up to B=128) so self_attn runs (M, B, 256) with exact
        scene-independent float32 reduction and deterministic edge-potential aggregation (matches B=1 to <1e-6)."""
        by_m = {}
        for idx_s, sc in enumerate(sub_scenes):
            by_m.setdefault(len(sc), []).append((idx_s, sc))
        out_all = [None] * len(sub_scenes)
        K = 20
        mrf = self.mrf
        enc = mrf.encoder_past
        n_heads = enc.self_attn.num_heads

        for M, items in by_m.items():
            for a in range(0, len(items), 64):
                chunk = items[a:a + 64]
                B_real = len(chunk)
                # Pad to fixed B=64 so cuBLAS GEMM tile selection is identical regardless of scene count
                pad_n = 64 - B_real
                padded = chunk + [chunk[-1]] * pad_n if pad_n > 0 else chunk
                B = 64
                sc_t = torch.stack([sc for _, sc in padded], 0)  # (B, M, 8, 2) CPU
                bp = sc_t.to(self.device) - self.fmean[:, None]  # (B, M, 8, 2)
                ip = bp[:, :, -1:]                               # (B, M, 1, 2)
                if mask_mode == 'cone':
                    tms = [torch.from_numpy(cone_mask_np(sc.numpy())[3].astype(np.float32)) for _, sc in padded]
                    tm = torch.stack(tms, 0).to(self.device)     # (B, M, M)
                else:
                    tm = (torch.cdist(ip[:, :, 0], ip[:, :, 0]) <= 3.0).float()  # (B, M, M)
                rel = bp - ip
                vel = torch.cat([rel[:, :, 1:] - rel[:, :, :-1], torch.zeros_like(rel[:, :, -1:])], dim=2)
                abs_feat = (bp - bp[:, 0:1, -1:]) if zero_abs_around_ego else bp
                Zt = torch.cat([abs_feat, rel, vel], -1).reshape(B * M, 8, 6)

                # Exact st_encoder_with_attn per scene of size M
                x_a = enc.relu(enc.spatial_conv(Zt.transpose(1, 2))).transpose(1, 2)
                _, st_x = enc.temporal_encoder(x_a)
                st_m = st_x[-1].view(B, M, -1).permute(1, 0, 2).contiguous()  # (M, B, 256)
                amask = tm.masked_fill(tm == 0, float('-inf')).masked_fill(tm == 1, 0.0)
                amask = amask.repeat_interleave(n_heads, dim=0)               # (B*n_heads, M, M)
                h_feat = enc.self_attn(st_m, st_m, st_m, attn_mask=amask)[0].permute(1, 0, 2).reshape(B * M, -1)

                # Exact MRF_CVAE sampling & stride rollout
                samp1 = mrf.box_muller_transform(
                    mrf.sample_past(h_feat).sigmoid().clamp(0.01, 0.99).reshape(B * M, K, mrf.z_dim).permute(1, 0, 2)
                )
                z1 = (samp1 * mrf.sigma1).reshape(K * B * M, mrf.z_dim)
                ext_h = h_feat.repeat(K, 1)
                ext_last = Zt[:, -1, :2].repeat(K, 1).unsqueeze(1)  # (K*B*M, 1, 2)
                xt1 = mrf.update_decoder(torch.cat([ext_h, z1], 1)).reshape(K * B * M, mrf.stride, 2)
                pred_seq = [xt1]

                # Match upstream MRF_CVAE: update_potential_edges runs on the first B*M slice (k=0)
                def _add_edge_pot(xt_feat, abs_pos_k0):
                    # abs_pos_k0: (B, M, 2)
                    diff = abs_pos_k0.unsqueeze(1) - abs_pos_k0.unsqueeze(2)  # (B, M, M, 2): scene_coords[None,:] - scene_coords[:,None]
                    dist = torch.cdist(abs_pos_k0.contiguous(), abs_pos_k0.contiguous())  # (B, M, M)
                    valid = (dist <= 3.0) & (dist > 1e-4)
                    if valid.any():
                        safe_d = torch.where(valid, dist, torch.ones_like(dist))
                        pot_in = torch.stack([diff[..., 0], diff[..., 1], 1.0 / safe_d], dim=-1)  # (B, M, M, 3)
                        pot_f = mrf.edge_potential_net(pot_in.reshape(-1, 3)).view(B, M, M, mrf.f2_dim)
                        pot_f = (pot_f * valid.unsqueeze(-1).float()).sum(dim=2).reshape(B * M, mrf.f2_dim)
                        xt_feat = xt_feat.clone()
                        xt_feat[:B * M] = xt_feat[:B * M] + pot_f
                    return xt_feat

                abs_xt1 = xt1 + ext_last
                for _t in range(mrf.stride, mrf.fut_step, mrf.stride):
                    xt_f = mrf.encoder_space_state(xt1.reshape(K * B * M, -1))
                    xt_f = _add_edge_pot(xt_f, abs_xt1[:B * M, -1, :].view(B, M, 2))
                    samp2 = mrf.box_muller_transform(
                        mrf.sample_spacestate(xt_f).sigmoid().clamp(0.01, 0.99).reshape(K, B * M, mrf.z_dim)
                    )
                    z2 = (samp2 * mrf.sigma2).reshape(K * B * M, mrf.z_dim)
                    d_xt = mrf.dynamics_decoder(torch.cat([xt_f, z2], 1)).reshape(K * B * M, mrf.stride, 2)
                    xt1 = xt1 + d_xt
                    pred_seq.append(xt1)
                    abs_xt1 = xt1 + ext_last

                ps = torch.cat(pred_seq, dim=1).reshape(K, B, M, mrf.fut_step, 2).cpu()
                pw = ps + sc_t[None, :, :, -1:, :]
                for b_i in range(B_real):
                    orig_idx, _ = chunk[b_i]
                    out_all[orig_idx] = pw[:, b_i].contiguous()  # (20, M, 12, 2)
        return out_all

    @torch.no_grad()
    def predict_scenes(self, obs_list, mode='raw'):
        if not obs_list:
            return []
        if mode == 'raw':
            return self._run_batched_subscenes(obs_list, mask_mode='cone' if self.native_cone else 'raw_3m')
        # Universal ego-subscene wrapper ('rad3', 'cone', 'inf'): center subscene origin at ego[-1] for translation invariance?
        # Wait: keep exact authors' coordinate frame (fmean) first so ADE stays faithful, while filtering neighbors to ego_indices!
        flat_subs, map_back = [], []
        for obs in obs_list:
            idxs = ego_indices(obs.numpy(), mode)
            map_back.append((len(flat_subs), len(idxs)))
            for idx in idxs:
                flat_subs.append(obs[idx])
        sub_preds = self._run_batched_subscenes(flat_subs, mask_mode=('cone' if mode == 'cone' else 'raw_3m'))
        res = []
        for start, n in map_back:
            ego_p = torch.stack([sub_preds[start + i][:, 0] for i in range(n)], 1)  # (20, N, 12, 2)
            res.append(ego_p.contiguous())
        return res


def make_runner(model_name, ds, repos_dir, fmean, device):
    cls_map = {
        'Resonance': ResonanceRunner,
        'PPT': PPTRunner,
        'MoFlow': MoFlowRunner,
        'MART': MARTRunner,
        'NMRF': NMRFRunner,
    }
    return cls_map[model_name](ds, repos_dir, fmean, device)


# ==============================================================================
# Evaluations: (A) Universal Mode + TTC-OSC, (B) Idea 1 Spatial Locality Audit
# ==============================================================================

def binned(vals, key, bins):
    idx = np.digitize(key, bins) - 1
    return [dict(lo=float(bins[b]), hi=float(bins[b + 1]), n=int((idx == b).sum()),
                 mean=float(vals[idx == b].mean()) if (idx == b).any() else None)
            for b in range(len(bins) - 1)]


def eval_universal_mode(runner, scenes, mode='raw', do_osc=True, do_sym_checks=False, precomputed_samps=None):
    obs_list = [o for o, _ in scenes]
    gt_list = [g for _, g in scenes]
    t0 = time.time()
    samp_list = precomputed_samps if precomputed_samps is not None else runner.predict_scenes(obs_list, mode=mode)
    eval_s = time.time() - t0
    osc_dev = 'cuda' if torch.cuda.is_available() else 'cpu'

    ade_all, fde_all, cen_all = [], [], []
    ade_close, cen_close, ade_app, cen_app = [], [], [], []
    coli_02, coli_04, coli_app = [], [], []

    osc_keys = ('rel', 'rand', 'bin', 'osc1', 'osc2', 'osc2_anc', 'max')
    cols = {k: [] for k in osc_keys}
    col04 = {k: [] for k in ('rel', 'osc2', 'osc2_anc')}
    enrg = {k: [] for k in ('rel', 'osc2', 'osc2_anc')}
    cols_app = {k: [] for k in ('rel', 'osc2', 'osc2_anc')}
    jades = {k: [] for k in ('rel', 'rand', 'osc2', 'osc2_anc', 'omin', 'omax')}
    scene_w, osc_ms = [], []
    rng_shuf = torch.Generator().manual_seed(12345)

    for (obs, gt), s in zip(scenes, samp_list):
        K, n, _, _ = s.shape
        obs_np, gt_np = obs.numpy(), gt.numpy()
        pin_t = s.mean(0)
        pin_np = pin_t.numpy().astype(np.float32)

        err = (s - gt[None]).norm(dim=-1)
        ade_k = err.mean(-1)
        ade_w = ade_k.min(0)[0].numpy().astype(np.float32)
        fde_w = err[..., -1].min(0)[0].numpy().astype(np.float32)
        cen_w = (pin_t - gt).norm(dim=-1).mean(-1).numpy().astype(np.float32)
        ade_all.append(ade_w); fde_all.append(fde_w); cen_all.append(cen_w)

        if n < 2:
            continue

        gm = detect_groups_np(obs_np)
        excl_np = np.eye(n, dtype=bool) | gm
        excl = torch.from_numpy(excl_np)

        d_obs, _, _, _ = cone_mask_np(obs_np)
        d_fut_gt = np.linalg.norm(gt_np[:, None] - gt_np[None, :], axis=-1).min(-1)
        d_fut_ng = np.where(excl_np, np.inf, d_fut_gt)
        close_m = (d_fut_ng < 1.5).any(-1)
        app_m = ((d_obs > 3.0) & (d_fut_ng < 1.5)).any(-1)
        if close_m.any():
            ade_close.append(ade_w[close_m]); cen_close.append(cen_w[close_m])
        if app_m.any():
            ade_app.append(ade_w[app_m]); cen_app.append(cen_w[app_m])

        d_pred_cen = np.linalg.norm(pin_np[:, None] - pin_np[None, :], axis=-1).min(-1)
        d_pred_cen = np.where(excl_np, np.inf, d_pred_cen)
        ci02 = (d_pred_cen < 0.2).any(-1).astype(np.float32)
        ci04 = (d_pred_cen < 0.4).any(-1).astype(np.float32)
        coli_02.append(ci02); coli_04.append(ci04)
        if app_m.any():
            coli_app.append(ci02[app_m])

        if not do_osc:
            continue

        t_osc0 = time.perf_counter()
        C_d, H02_d, H04_d, Epair_d = ttc_osc_costs(s.to(osc_dev), obs[:, -1].to(osc_dev))
        C, H02, H04, Epair = C_d.cpu(), H02_d.cpu(), H04_d.cpu(), Epair_d.cpu()
        sig_osc2 = solve_ttc_osc(C, excl, sweeps=2)
        osc_ms.append((time.perf_counter() - t_osc0) * 1000.0)

        sig_osc2_anc = solve_ttc_osc_anchor(C, excl, eps_anchor=1e-3, sweeps=2)
        sig_rel = torch.arange(K, dtype=torch.long).repeat(n, 1)
        sig_osc1 = solve_ttc_osc(C, excl, sweeps=1)
        sig_bin = assign_seq(H02, excl, maximize=False, binary_any=True)
        sig_max = assign_seq(H02, excl, maximize=True, binary_any=True)
        sig_rands = [torch.stack([torch.randperm(K, generator=rng_shuf) for _ in range(n)]) for _ in range(5)]

        err_nk = ade_k.T.contiguous()
        for kname, sig in (('rel', sig_rel), ('bin', sig_bin), ('osc1', sig_osc1),
                           ('osc2', sig_osc2), ('osc2_anc', sig_osc2_anc), ('max', sig_max)):
            c2, c4, ep = eval_coupling(H02, H04, Epair, sig, excl)
            cols[kname].append(c2)
            if kname in col04:
                col04[kname].append(c4); enrg[kname].append(ep)
                if app_m.any():
                    cols_app[kname].append(c2[app_m])
            if kname in jades:
                jades[kname].append(jade_for_sigma(err_nk, sig))

        r_c2 = [eval_coupling(H02, H04, Epair, sr, excl)[0] for sr in sig_rands]
        cols['rand'].append(np.mean(r_c2, axis=0))
        jades['rand'].append(float(np.mean([jade_for_sigma(err_nk, sr) for sr in sig_rands])))
        jmin, jmax = oracle_jade_bounds(err_nk)
        jades['omin'].append(jmin); jades['omax'].append(jmax)
        scene_w.append(n)

    def _m(lst):
        if not lst:
            return None
        arr = np.concatenate(lst) if isinstance(lst[0], np.ndarray) else np.asarray(lst, dtype=np.float64)
        return float(arr.mean()) if len(arr) else None

    out = dict(
        mode=mode, n_scenes=len(scenes), n_peds=int(sum(len(o) for o in obs_list)),
        ade_all=_m(ade_all), fde_all=_m(fde_all), cen_ade_all=_m(cen_all),
        n_close=int(sum(len(x) for x in ade_close)) if ade_close else 0,
        ade_close=_m(ade_close), cen_close=_m(cen_close),
        n_approach=int(sum(len(x) for x in ade_app)) if ade_app else 0,
        ade_approach=_m(ade_app), cen_approach=_m(cen_app),
        coli_02=_m(coli_02), coli_04=_m(coli_04), coli_approach=_m(coli_app),
        eval_s=round(eval_s, 2),
    )
    if do_osc and scene_w:
        w = np.asarray(scene_w, dtype=np.float64)
        out['osc'] = {
            **{f'cols_{k}': _m(cols[k]) for k in osc_keys},
            'col04_rel': _m(col04['rel']), 'col04_osc2': _m(col04['osc2']), 'col04_osc2_anc': _m(col04['osc2_anc']),
            'energy_rel': _m(enrg['rel']), 'energy_osc2': _m(enrg['osc2']),
            'cols_app_rel': _m(cols_app['rel']), 'cols_app_osc2': _m(cols_app['osc2']),
            **{f'jade_{k}': float(np.average(jades[k], weights=w)) for k in jades},
            'osc2_ms_mean': float(np.mean(osc_ms)),
        }

    if do_sym_checks:
        # 1. Permutation order invariance check (up to 80 multi-agent scenes; exact symmetry check)
        rng = np.random.default_rng(2027)
        multi_all = [i for i, o in enumerate(obs_list) if len(o) >= 2]
        step_m = max(1, len(multi_all) // 80)
        multi_idx = multi_all[::step_m][:80]
        perms = [rng.permutation(len(obs_list[i])) for i in multi_idx]
        perm_obs = [obs_list[i][pm] for i, pm in zip(multi_idx, perms)]
        perm_samps = runner.predict_scenes(perm_obs, mode=mode)
        psh = []
        for idx_sc, pm, sp in zip(multi_idx, perms, perm_samps):
            inv = np.argsort(pm)
            p_base = samp_list[idx_sc].mean(0).numpy()[:, -1]       # (N, 2)
            p_perm = sp.mean(0).numpy()[inv, -1]                     # (N, 2)
            psh.append(np.linalg.norm(p_base - p_perm, axis=-1))
        psh_arr = np.concatenate(psh) if psh else np.zeros(1)

        # 2. Inside-Cone vs Outside-Cone removal check (up to 40 evenly-spaced N>=3 scenes, up to 8 removals/scene)
        n3_all = [i for i, o in enumerate(obs_list) if len(o) >= 3]
        max_sym_n3 = 5 if runner.ego_only else 40
        step_c = max(1, len(n3_all) // max_sym_n3)
        n3_idx = n3_all[::step_c][:max_sym_n3]
        sub_obs, meta_sub = [], []
        for idx_sc in n3_idx:
            ob = obs_list[idx_sc]
            n = len(ob)
            r_step = max(1, n // 8)
            for rem in range(0, n, r_step):
                keep = [u for u in range(n) if u != rem]
                sub_obs.append(ob[keep])
                meta_sub.append((idx_sc, rem, keep))
        sub_samps = runner.predict_scenes(sub_obs, mode=mode)
        in_sh, out_sh = [], []
        for (idx_sc, rem, keep), sp in zip(meta_sub, sub_samps):
            ob_np = obs_list[idx_sc].numpy()
            _, _, _, in_c = cone_mask_np(ob_np)
            p_base = samp_list[idx_sc].mean(0).numpy()[keep, -1]
            p_sub = sp.mean(0).numpy()[:, -1]
            sh = np.linalg.norm(p_base - p_sub, axis=-1)
            for loc_u, orig_u in enumerate(keep):
                if in_c[orig_u, rem]:
                    in_sh.append(float(sh[loc_u]))
                else:
                    out_sh.append(float(sh[loc_u]))
        out['sym'] = dict(
            perm_mean=float(psh_arr.mean()), perm_max=float(psh_arr.max()),
            in_cone_shift=float(np.mean(in_sh)) if in_sh else None,
            out_cone_shift=float(np.mean(out_sh)) if out_sh else 0.0,
            out_cone_max=float(np.max(out_sh)) if out_sh else 0.0,
            n_in=len(in_sh), n_out=len(out_sh),
        )
    return out, samp_list


def eval_idea1_locality(runner, scenes, base_samps):
    """Exact single-pedestrian removal audit across N>=3 scenes (matches I1-locality metrics & distance bins).
    # ponytail: cap at 250 evenly-strided N>=3 scenes on dense splits (univ/zara2 -> >40,000 pairs, SE < 0.2 mm) so Kaggle finishes in ~12 min
    """
    obs_list = [o for o, _ in scenes]
    n3_all = [i for i, o in enumerate(obs_list) if len(o) >= 3]
    step_l = max(1, len(n3_all) // 250)
    n3_idx = n3_all if runner.ego_only else n3_all[::step_l][:250]
    if runner.ego_only:
        # Run empirical check on 5 evenly-spaced scenes (up to 4 removals/scene) to verify <1e-5 machine-exact ego-only behavior
        v_step = max(1, len(n3_all) // 5)
        verify_idx = n3_all[::v_step][:5]
        sub_obs, sub_meta = [], []
        for idx_sc in verify_idx:
            ob = obs_list[idx_sc]
            n = len(ob)
            for rem in range(0, n, max(1, n // 4)):
                keep = [u for u in range(n) if u != rem]
                sub_obs.append(ob[keep]); sub_meta.append((idx_sc, rem, keep))
        sub_samps = runner.predict_scenes(sub_obs, mode='raw')
        v_shifts = []
        for (idx_sc, rem, keep), sp in zip(sub_meta, sub_samps):
            pb = base_samps[idx_sc].mean(0).numpy()[keep]
            ps = sp.mean(0).numpy()
            v_shifts.append(np.linalg.norm(ps[:, -1] - pb[:, -1], axis=-1))
        emp_max = float(np.concatenate(v_shifts).max()) if v_shifts else 0.0
        assert emp_max < 1e-5, f'Expected ego_only model to have <1e-5 shift, got {emp_max}'

    ch_end, ch_ade, dd_min, dd_last, vv = [], [], [], [], []
    if runner.ego_only:
        for idx_sc in n3_idx:
            ob_b = obs_list[idx_sc].numpy()
            n = len(ob_b)
            for rem in range(n):
                keep = [u for u in range(n) if u != rem]
                ob_rem, ob_j = ob_b[keep], ob_b[rem]
                d_t = np.linalg.norm(ob_rem - ob_j[None], axis=-1)
                v_all = ob_b[:, 1:] - ob_b[:, :-1]
                dv = np.linalg.norm(v_all[keep] - v_all[rem][None], axis=-1).mean(-1)
                z = np.zeros(len(keep), dtype=np.float32)
                ch_end.append(z); ch_ade.append(z); dd_min.append(d_t.min(-1)); dd_last.append(d_t[:, -1]); vv.append(dv)
    else:
        sub_obs, sub_meta = [], []
        for idx_sc in n3_idx:
            ob = obs_list[idx_sc]
            n = len(ob)
            # ponytail: cap at 10 evenly-strided removals per crowded scene (univ N~50 -> >60,000 pairs in 5s vs 40 min)
            r_step = max(1, n // 10)
            for rem in range(0, n, r_step):
                keep = [u for u in range(n) if u != rem]
                sub_obs.append(ob[keep])
                sub_meta.append((idx_sc, rem, keep))
        sub_samps = runner.predict_scenes(sub_obs, mode='raw')
        for (idx_sc, rem, keep), sp in zip(sub_meta, sub_samps):
            ob_b = obs_list[idx_sc].numpy()
            pb = base_samps[idx_sc].mean(0).numpy()[keep]
            ps = sp.mean(0).numpy()
            ob_rem, ob_j = ob_b[keep], ob_b[rem]
            d_t = np.linalg.norm(ob_rem - ob_j[None], axis=-1)
            v_all = ob_b[:, 1:] - ob_b[:, :-1]
            dv = np.linalg.norm(v_all[keep] - v_all[rem][None], axis=-1).mean(-1)
            ch_end.append(np.linalg.norm(ps[:, -1] - pb[:, -1], axis=-1))
            ch_ade.append(np.linalg.norm(ps - pb, axis=-1).mean(-1))
            dd_min.append(d_t.min(-1)); dd_last.append(d_t[:, -1]); vv.append(dv)

    if not ch_end:
        return None
    ch = np.concatenate(ch_end)
    ca = np.concatenate(ch_ade)
    dm = np.concatenate(dd_min)
    dv = np.concatenate(vv)
    far_m = dm > 5.0
    return dict(
        n_scenes_n3=len(n3_idx),
        n_pairs=int(len(ch)),
        mean=float(ch.mean()),
        mean_ade_shift=float(ca.mean()),
        near=float(ch[dm < 2.0].mean()) if (dm < 2.0).any() else None,
        mid_3_5=float(ch[(dm >= 3.0) & (dm <= 5.0)].mean()) if ((dm >= 3.0) & (dm <= 5.0)).any() else None,
        far=float(ch[far_m].mean()) if far_m.any() else None,
        vfar_10=float(ch[dm > 10.0].mean()) if (dm > 10.0).any() else None,
        max_gt3=float(ch[dm > 3.0].max()) if (dm > 3.0).any() else 0.0,
        max_gt6=float(ch[dm > 6.0].max()) if (dm > 6.0).any() else 0.0,
        share_gt_10cm=float((ch > 0.1).mean()),
        by_dist=binned(ch, dm, D_BINS),
        by_dv_far=binned(ch[far_m], dv[far_m], V_BINS) if far_m.any() else [],
    )


def mean_none(vals):
    v = [x for x in vals if x is not None]
    return float(np.mean(v)) if v else None


def fmt(x, d=4):
    return '—' if x is None else f'{x:.{d}f}'


def write_summary(results, out_prefix):
    summary = {'idea1_locality': {}, 'input_wrapper': {}, 'symmetry_checks': {}, 'osc_models': {}, 'nmrf_native_ablation': results.get('nmrf_native_ablation', {})}

    for m, ds_dict in results['models'].items():
        if not ds_dict:
            continue
        # 1. Locality summary
        loc_cells = {ds: v['locality'] for ds, v in ds_dict.items() if v.get('locality')}
        if loc_cells:
            near = mean_none([c['near'] for c in loc_cells.values()])
            far = mean_none([c['far'] for c in loc_cells.values()])
            # 4-split curve excluding eth (since eth has 0 pairs >10 m)
            dss_4 = [d for d in ('hotel', 'univ', 'zara1', 'zara2') if d in loc_cells]
            curve_4 = []
            for b_i in range(len(D_BINS) - 1):
                curve_4.append(mean_none([loc_cells[d]['by_dist'][b_i]['mean'] for d in dss_4]))
            summary['idea1_locality'][m] = dict(
                venue=META_INFO[m][0],
                n_ds=len(loc_cells),
                ade=mean_none([ds_dict[d]['raw']['ade_all'] for d in ds_dict]),
                fde=mean_none([ds_dict[d]['raw']['fde_all'] for d in ds_dict]),
                near=near,
                far=far,
                far_over_near=(far / near) if (near and near > 1e-6 and far is not None) else None,
                max_gt3=max(c['max_gt3'] for c in loc_cells.values()),
                max_gt6=max(c['max_gt6'] for c in loc_cells.values()),
                share_gt_10cm=mean_none([c['share_gt_10cm'] for c in loc_cells.values()]),
                curve_4split=curve_4,
                per_ds=loc_cells,
            )

        # 2. Input wrapper + symmetry checks
        modes_out = {}
        for mode in ('raw', 'rad3', 'cone'):
            recs = {ds: v[mode] for ds, v in ds_dict.items() if mode in v}
            if not recs:
                continue
            osc_l = [r['osc'] for r in recs.values() if 'osc' in r]
            modes_out[mode] = dict(
                n_ds=len(recs),
                ade=mean_none([r['ade_all'] for r in recs.values()]),
                fde=mean_none([r['fde_all'] for r in recs.values()]),
                ade_close=mean_none([r['ade_close'] for r in recs.values()]),
                ade_approach=mean_none([r['ade_approach'] for r in recs.values()]),
                coli_02=mean_none([r['coli_02'] for r in recs.values()]),
                cols_rel=mean_none([o['cols_rel'] for o in osc_l]),
                cols_osc2=mean_none([o['cols_osc2'] for o in osc_l]),
                cols_osc2_anc=mean_none([o['cols_osc2_anc'] for o in osc_l]),
                per_ds=recs,
            )
        summary['input_wrapper'][m] = modes_out

        syms = [v['cone']['sym'] for v in ds_dict.values() if 'cone' in v and 'sym' in v['cone']]
        if syms:
            summary['symmetry_checks'][m] = dict(
                perm_mean=mean_none([s['perm_mean'] for s in syms]),
                perm_max=max(s['perm_max'] for s in syms),
                in_cone_shift=mean_none([s['in_cone_shift'] for s in syms]),
                out_cone_shift=mean_none([s['out_cone_shift'] for s in syms]),
                out_cone_max=max(s['out_cone_max'] for s in syms),
            )

        # 3. Output TTC-OSC summary
        raw_recs = {ds: v['raw'] for ds, v in ds_dict.items() if 'raw' in v}
        osc_l = [r['osc'] for r in raw_recs.values() if 'osc' in r]
        summary['osc_models'][m] = dict(
            n_ds=len(raw_recs),
            ade=mean_none([r['ade_all'] for r in raw_recs.values()]),
            fde=mean_none([r['fde_all'] for r in raw_recs.values()]),
            coli_02=mean_none([r['coli_02'] for r in raw_recs.values()]),
            cols_rel=mean_none([o['cols_rel'] for o in osc_l]),
            cols_rand=mean_none([o['cols_rand'] for o in osc_l]),
            cols_bin=mean_none([o['cols_bin'] for o in osc_l]),
            cols_osc1=mean_none([o['cols_osc1'] for o in osc_l]),
            cols_osc2=mean_none([o['cols_osc2'] for o in osc_l]),
            cols_osc2_anc=mean_none([o['cols_osc2_anc'] for o in osc_l]),
            cols_max=mean_none([o['cols_max'] for o in osc_l]),
            col04_rel=mean_none([o['col04_rel'] for o in osc_l]),
            col04_osc2=mean_none([o['col04_osc2'] for o in osc_l]),
            jade_omin=mean_none([o['jade_omin'] for o in osc_l]),
            jade_rel=mean_none([o['jade_rel'] for o in osc_l]),
            jade_osc2=mean_none([o['jade_osc2'] for o in osc_l]),
            jade_osc2_anc=mean_none([o['jade_osc2_anc'] for o in osc_l]),
            jade_omax=mean_none([o['jade_omax'] for o in osc_l]),
            osc2_ms=mean_none([o['osc2_ms_mean'] for o in osc_l]),
        )

    json.dump(summary, open(out_prefix + '.json', 'w', encoding='utf-8'), indent=1)

    lines = ['# IJCAI 2027 Frontier 2024–2025 Models Benchmark (`Resonance`, `MoFlow`, `NMRF`, `MART`, `PPT`)\n']
    lines.append('## Table A: Idea 1 Spatial Locality Audit on 2024–2025 Models\n')
    lines.append('| Model | Venue | Splits | minADE20 | Near `<2m` | Far `>5m` | `Far/Near` | Max `>3m` | `0–1` | `1–2` | `2–3` | `3–5` | `5–10` | `>10m` |')
    lines.append('|---|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for m, lc in summary['idea1_locality'].items():
        c4 = lc['curve_4split']
        cstr = ' | '.join(fmt(x, 4) for x in c4)
        lines.append(f"| **{m}** | {lc['venue']} | {lc['n_ds']} | {fmt(lc['ade'],3)} | {fmt(lc['near'],4)} | "
                     f"**{fmt(lc['far'],4)}** | **{fmt(lc['far_over_near'],2)}** | {fmt(lc['max_gt3'],3)} | {cstr} |")

    lines.append('\n## Table B: Universal Input Wrapper (`Raw` vs `Static-3m` vs `Kinematic TTC-Cone`)\n')
    lines.append('| Model | Raw ADE | 3m ADE | Cone ADE | Raw Appr. ADE | 3m Appr. ADE | Cone Appr. ADE | Perm Max (m) | Out-Cone Max (m) |')
    lines.append('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for m, md in summary['input_wrapper'].items():
        rw, r3, cn = md.get('raw', {}), md.get('rad3', {}), md.get('cone', {})
        sy = summary['symmetry_checks'].get(m, {})
        lines.append(f"| **{m}** | {fmt(rw.get('ade'),3)} | {fmt(r3.get('ade'),3)} | {fmt(cn.get('ade'),3)} | "
                     f"{fmt(rw.get('ade_approach'),3)} | {fmt(r3.get('ade_approach'),3)} | {fmt(cn.get('ade_approach'),3)} | "
                     f"{fmt(sy.get('perm_max'),6)} | {fmt(sy.get('out_cone_max'),6)} |")

    lines.append('\n## Table C: Universal Output Interface (`TTC-OSC` & Anchor-Preserving `TTC-OSC`)\n')
    lines.append('| Model | minADE20 | Col-S Rel | **Col-S OSC2** | **Col-S OSC2-Anc** | Col-S Max | JADE [OracleMin, Rel, OSC2, OSC2-Anc, OracleMax] | ms/sc |')
    lines.append('|---|---:|---:|---:|---:|---:|---|---:|')
    for m, o in summary['osc_models'].items():
        jstr = f"[{fmt(o['jade_omin'],3)}, {fmt(o['jade_rel'],3)}, {fmt(o['jade_osc2'],3)}, {fmt(o['jade_osc2_anc'],3)}, {fmt(o['jade_omax'],3)}]"
        lines.append(f"| **{m}** | {fmt(o['ade'],3)} | {fmt(o['cols_rel'],4)} | **{fmt(o['cols_osc2'],4)}** | "
                     f"**{fmt(o['cols_osc2_anc'],4)}** | {fmt(o['cols_max'],4)} | {jstr} | {fmt(o['osc2_ms'],1)} |")

    if summary['nmrf_native_ablation']:
        na = summary['nmrf_native_ablation']
        lines.append('\n## Table D: Surgical Ablation on ICLR 2025 `NMRF` (`Static-3m` vs Native `TTC-Cone` Graph)\n')
        lines.append('| Split | Static-3m ADE | Native-Cone ADE | Static-3m Appr. ADE | Native-Cone Appr. ADE | Static-3m Col-S | Native-Cone+OSC Col-S |')
        lines.append('|---|---:|---:|---:|---:|---:|---:|')
        for ds, v in na.items():
            lines.append(f"| {ds} | {fmt(v['raw_ade'],4)} | {fmt(v['cone_ade'],4)} | {fmt(v['raw_app'],4)} | "
                         f"{fmt(v['cone_app'],4)} | {fmt(v['raw_cols'],4)} | **{fmt(v['cone_osc_cols'],4)}** |")

    open(out_prefix + '.md', 'w', encoding='utf-8').write('\n'.join(lines) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--eth-root', required=True)
    ap.add_argument('--repos-dir', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--models', nargs='+', default=MODELS_ALL)
    ap.add_argument('--datasets', nargs='+', default=ALL_DS)
    ap.add_argument('--smoke', action='store_true', help='Fast 12-scene smoke check per model/split')
    ap.add_argument('--strict-imports', action='store_true', help='Block all site-packages except stdlib + torch/numpy/scipy/yaml')
    a = ap.parse_args()

    eth_root = os.path.abspath(a.eth_root)
    repos_dir = os.path.abspath(a.repos_dir)
    out_dir = os.path.abspath(a.out)
    os.makedirs(out_dir, exist_ok=True)
    repo_subpaths = [os.path.join(repos_dir, d) for d in os.listdir(repos_dir) if os.path.isdir(os.path.join(repos_dir, d))]
    install_shims(force_all=a.strict_imports)
    if a.strict_imports:
        install_strict_import_sandbox(repo_subpaths)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    max_sc = 12 if a.smoke else 0
    ds_cache = {}
    for ds in a.datasets:
        ds_cache[ds] = load_eth_ucy_scenes(eth_root, ds, max_scenes=max_sc)
        print(f"[DATA] {ds}: {len(ds_cache[ds][0])} scenes, file_mean={ds_cache[ds][1].round(3).tolist()}", flush=True)

    results = {'models': {}, 'nmrf_native_ablation': {}}
    save_json = os.path.join(out_dir, 'wave2025_raw.json')
    if os.path.exists(save_json) and not a.smoke:
        results = json.load(open(save_json, encoding='utf-8'))

    t_start = time.time()
    for m in a.models:
        results['models'].setdefault(m, {})
        for ds in a.datasets:
            if ds in results['models'][m] and not a.smoke:
                print(f"[SKIP DONE] {m} {ds}", flush=True)
                continue
            scenes, fmean = ds_cache[ds]
            cwd_bak = os.getcwd()
            clean_repo_modules(repo_subpaths)
            try:
                random.seed(0); np.random.seed(0); torch.manual_seed(0)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(0)
                runner = make_runner(m, ds, repos_dir, fmean, device)
                if not runner.available:
                    print(f"[N/A] {m} {ds}: checkpoint not released by authors", flush=True)
                    continue
                t0 = time.time()
                raw_res, base_samps = eval_universal_mode(runner, scenes, mode='raw', do_osc=True, do_sym_checks=False)
                if runner.ego_only:
                    # Ego-only models (agents=1) have identical outputs for raw/rad3/cone; reuse base_samps & verify cone symmetries!
                    rad3_res = dict(raw_res, mode='rad3')
                    cone_res, _ = eval_universal_mode(runner, scenes, mode='cone', do_osc=False, do_sym_checks=True, precomputed_samps=base_samps)
                    if 'osc' in raw_res:
                        cone_res['osc'] = raw_res['osc']
                else:
                    rad3_res, _ = eval_universal_mode(runner, scenes, mode='rad3', do_osc=False, do_sym_checks=False)
                    cone_res, _ = eval_universal_mode(runner, scenes, mode='cone', do_osc=True, do_sym_checks=True)
                loc_res = eval_idea1_locality(runner, scenes, base_samps)

                results['models'][m][ds] = dict(raw=raw_res, rad3=rad3_res, cone=cone_res, locality=loc_res)
                dt = time.time() - t0
                print(f"[{(time.time()-t_start)/60:5.1f}m] OK {m:10s} {ds:6s} | "
                      f"ADE raw={raw_res['ade_all']:.4f} 3m={rad3_res['ade_all']:.4f} cone={cone_res['ade_all']:.4f} | "
                      f"Near={fmt(loc_res['near'] if loc_res else None,4)} Far={fmt(loc_res['far'] if loc_res else None,4)} | "
                      f"ColS {fmt(raw_res.get('osc',{}).get('cols_rel'),4)}->{fmt(raw_res.get('osc',{}).get('cols_osc2_anc'),4)} "
                      f"PermMax={cone_res['sym']['perm_max']:.6f} OutConeMax={cone_res['sym']['out_cone_max']:.6f} [{dt:.1f}s]",
                      flush=True)

                if m == 'NMRF':
                    clean_repo_modules(repo_subpaths)
                    nat_runner = NMRFRunner(ds, repos_dir, fmean, device, native_cone=True)
                    nat_res, _ = eval_universal_mode(nat_runner, scenes, mode='raw', do_osc=True, do_sym_checks=False)
                    results['nmrf_native_ablation'][ds] = dict(
                        raw_ade=raw_res['ade_all'], cone_ade=nat_res['ade_all'],
                        raw_app=raw_res['ade_approach'], cone_app=nat_res['ade_approach'],
                        raw_cols=raw_res.get('osc', {}).get('cols_rel'),
                        cone_osc_cols=nat_res.get('osc', {}).get('cols_osc2_anc'),
                    )
            finally:
                os.chdir(cwd_bak)

            json.dump(results, open(save_json, 'w', encoding='utf-8'), indent=1)
            write_summary(results, os.path.join(out_dir, 'wave2025_summary'))

    write_summary(results, os.path.join(out_dir, 'wave2025_summary'))
    print(f"ALL DONE in {(time.time()-t_start)/60:.1f} min -> {out_dir}/wave2025_summary.md", flush=True)


if __name__ == '__main__':
    main()
