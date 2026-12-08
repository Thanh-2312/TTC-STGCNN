"""Train & evaluate 2024-2025 multimodal SOTA predictors (MART ECCV'24 & Resonance ICCV'25) from scratch
with Raw (published global) vs Static-3m (native 1-hop) vs Kinematic TTC-Cone (native 1-hop, Theorem 1).

Usage:
  python src/train_sota_2025.py --selftest
  python src/train_sota_2025.py --eth-root ../datasets_eth_hotels_ --res-root repos_2025/Resonance_ICCV2025 \
      --arch mart --mode cone --ds eth --seed 0 --epochs 200 --out runs/sota_test
"""
import argparse, copy, glob, json, math, os, random, sys, time, types, warnings
warnings.filterwarnings('ignore', category=SyntaxWarning)
_orig_makedirs = os.makedirs
os.makedirs = lambda name, mode=0o777, exist_ok=False: _orig_makedirs(name, mode=mode, exist_ok=True)
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UNIV = os.path.join(ROOT, 'colab', 'universal')
for _p in (ROOT, os.path.join(ROOT, 'src'), UNIV):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from wrap_utils import (detect_groups_np, cone_mask_np, ego_indices, ttc_osc_costs,
                        eval_coupling, assign_seq, solve_ttc_osc, jade_for_sigma, oracle_jade_bounds)

D_BINS = [0.0, 1.0, 2.0, 3.0, 5.0, 10.0, np.inf]
V_BINS = [0.0, 0.05, 0.1, 0.2, 0.4, np.inf]


def install_strict_import_sandbox(allowed_roots):
    """Block every site-packages import except stdlib + {torch, numpy, scipy, yaml} to match clean Kaggle runtimes."""
    import importlib.abc
    if torch.cuda.is_available():
        torch.cuda.init()
    _ = torch.optim.Adam([torch.zeros(1, requires_grad=True)])
    allowed_top = set(sys.stdlib_module_names) | {'torch', 'triton', 'sympy', 'mpmath', 'typing_extensions', 'numpy', 'scipy', 'yaml', 'wrap_utils', '__main__', '_virtualenv'}

    class _StrictFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            top = fullname.split('.')[0]
            if top in allowed_top or fullname in sys.modules or top in sys.modules:
                return None
            search_dirs = [os.getcwd(), ROOT, os.path.join(ROOT, 'src'), UNIV, *[os.path.abspath(r) for r in allowed_roots]]
            for d in search_dirs:
                if os.path.isfile(os.path.join(d, top + '.py')) or os.path.isdir(os.path.join(d, top)):
                    return None
            raise ModuleNotFoundError(f"[STRICT-SANDBOX] Blocked external import: '{fullname}'")

    sys.meta_path.insert(0, _StrictFinder())


def _make_shim_mod(name):
    import importlib.machinery
    m = types.ModuleType(name)
    m.__spec__ = importlib.machinery.ModuleSpec(name, None)
    return m


def install_minimal_shims(force_all=False):
    for modn in ('tensorboard', 'torch.utils.tensorboard', 'torch.utils.tensorboard.writer', 'tensorboardX'):
        if modn not in sys.modules:
            m = _make_shim_mod(modn)
            m.SummaryWriter = lambda *a, **k: types.SimpleNamespace(add_scalar=lambda *x, **y: None, close=lambda: None)
            sys.modules[modn] = m
    for opt_mod in ('cv2', 'seaborn', 'matplotlib', 'matplotlib.pyplot'):
        if force_all or opt_mod not in sys.modules:
            try:
                if force_all:
                    raise ImportError
                __import__(opt_mod)
            except ImportError:
                mm = _make_shim_mod(opt_mod)
                mm.use = lambda *a, **k: None
                sys.modules[opt_mod] = mm
    if 'matplotlib' in sys.modules and 'matplotlib.pyplot' in sys.modules:
        sys.modules['matplotlib'].pyplot = sys.modules['matplotlib.pyplot']
    try:
        if force_all:
            raise ImportError
        import tqdm  # noqa: F401
    except ImportError:
        tm = _make_shim_mod('tqdm')
        tm.tqdm = lambda it=None, *a, **k: it
        sys.modules['tqdm'] = tm


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def keyed_randn(obs_np, tail_shape, call_id=0):
    """Order-invariant SplitMix64 + Box-Muller normal keyed strictly on each pedestrian's (8,2) trajectory."""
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


def load_eth_split(eth_root, ds, split):
    """Standard Social-GAN / MART sliding-window reader (obs=8, pred=12, skip=1, min_ped>1) -> list of (obs (N,8,2), gt (N,12,2))."""
    if eth_root.startswith('cache:'):
        cdir = eth_root.split('cache:', 1)[1]
        raw = torch.load(os.path.join(cdir, f'{ds}_{split}.pt'), weights_only=False)
        return [(s['obs'].permute(0, 2, 1).contiguous().float(),
                 s['pred'].permute(0, 2, 1).contiguous().float())
                for s in raw if len(s['obs']) > 1]
    cache_dir = os.environ.get('SOTA_SPLIT_CACHE', '')
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        cfile = os.path.join(cache_dir, f'{ds}_{split}.pt')
        if os.path.exists(cfile):
            return torch.load(cfile, weights_only=False)
    sdir = os.path.join(eth_root, ds, split)
    files = sorted(glob.glob(os.path.join(sdir, '*.txt')))
    assert files, f'No txt files in {sdir}'
    scenes = []
    for path in files:
        rows = []
        with open(path, 'r', encoding='utf-8', errors='ignore') as f:
            for line in f:
                parts = line.strip().replace('\t', ' ').split()
                if len(parts) >= 4:
                    rows.append([float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3])])
        if not rows:
            continue
        data = np.asarray(rows, dtype=np.float64)
        frames = np.unique(data[:, 0]).tolist()
        fmap = {fr: i for i, fr in enumerate(frames)}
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
                ps = np.around(ps, decimals=4)
                p0 = fmap[ps[0, 0]] - idx
                p1 = fmap[ps[-1, 0]] - idx + 1
                if p1 - p0 != seq_len:
                    continue
                ped_trajs.append(ps[:, 2:4])
            if len(ped_trajs) > 1:
                arr = np.stack(ped_trajs, axis=0).astype(np.float32)
                scenes.append((torch.from_numpy(arr[:, :8, :]).contiguous(),
                               torch.from_numpy(arr[:, 8:, :]).contiguous()))
    if cache_dir:
        torch.save(scenes, os.path.join(cache_dir, f'{ds}_{split}.pt'))
    return scenes


def solve_ttc_osc_anchor(C, excl, eps_anchor=1e-3, sweeps=2):
    from scipy.optimize import linear_sum_assignment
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
# 1. Causal MART (ECCV 2024): Exact Raw vs Native 1-hop Rad3 vs Native TTC-Cone
# ==============================================================================

def causal_mask_torch(x_abs, mode, valid_ped=None, r_near=3.0, r_cpa=2.0, horizon=12.0):
    """x_abs: (B, N, 8, 2) -> (B, N, N) bool causal mask matching wrap_utils.cone_mask_np in float64."""
    base_mode = mode[:-4] if mode.endswith('_rel') else mode
    B, N, _, _ = x_abs.shape
    eye = torch.eye(N, dtype=torch.bool, device=x_abs.device).unsqueeze(0)
    if base_mode == 'raw':
        m = torch.ones((B, N, N), dtype=torch.bool, device=x_abs.device)
    else:
        xd = x_abs.double()
        d_obs = (xd.unsqueeze(2) - xd.unsqueeze(1)).norm(dim=-1).amin(dim=-1)  # (B, N, N)
        if base_mode == 'rad3':
            m = (d_obs <= r_near) | eye
        elif base_mode == 'cone':
            v_bar = (xd[:, :, 7, :] - xd[:, :, 4, :]) / 3.0
            dx = xd[:, None, :, 7, :] - xd[:, :, None, 7, :]
            dv = v_bar[:, None, :, :] - v_bar[:, :, None, :]
            vsq = (dv * dv).sum(dim=-1).clamp(min=1e-6)
            t_star = (-(dx * dv).sum(dim=-1) / vsq).clamp(0.0, horizon)
            d_cpa = (dx + t_star.unsqueeze(-1) * dv).norm(dim=-1)
            m = (d_obs <= r_near) | (d_cpa <= r_cpa) | eye
        else:
            raise ValueError(f'Unknown mode: {mode}')
    if valid_ped is not None:
        m = (m & valid_ped[:, None, :]) | eye
    return m


class _MartSubMLP(nn.Module):
    """Matches MART prt.py / hrt.py MLP (ModuleList `.layers`)."""
    def __init__(self, input_dim, output_dim, hidden_size=(128,)):
        super().__init__()
        dims = [input_dim, *hidden_size, output_dim]
        self.layers = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(len(dims) - 1)])
        self.activation = nn.ReLU()

    def forward(self, x):
        for i, lyr in enumerate(self.layers):
            x = lyr(x)
            if i < len(self.layers) - 1:
                x = self.activation(x)
        return x


class _MartDecMLP(nn.Module):
    """Matches MART mart.py Decoder MLP (Sequential `.layers`)."""
    def __init__(self, input_dim, output_dim, hidden_dims=(128, 64)):
        super().__init__()
        dims = [input_dim, *hidden_dims, output_dim]
        lyrs = []
        for i in range(len(dims) - 1):
            lyrs.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                lyrs.append(nn.ReLU(inplace=True))
        self.layers = nn.Sequential(*lyrs)

    def forward(self, x):
        return self.layers(x)


class _PosAgentEnc(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_t_len=200):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.d_model = d_model
        self.fc = nn.Linear(2 * d_model, d_model)
        pe = torch.zeros(max_t_len, d_model)
        pos = torch.arange(0, max_t_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe)

    def forward(self, x, num_a):
        pe = self.pe[:x.shape[1], :][None].repeat(num_a, 1, 1)
        return self.dropout(self.fc(torch.cat([x, pe], dim=-1)))


class _STE2(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inp):
        ctx.save_for_backward(inp)
        return (inp > 0).float()

    @staticmethod
    def backward(ctx, grad_out):
        inp, = ctx.saved_tensors
        g = grad_out.clone()
        m = torch.abs(inp) <= 0.5
        g[m] *= 2.0 - 4.0 * torch.abs(inp[m])
        g[~m] = 0.0
        return g


class _AdaptiveGroup(nn.Module):
    def __init__(self):
        super().__init__()
        self.th = nn.Parameter(torch.Tensor([0.5]))

    def forward(self, node_features):
        t = F.normalize(node_features, p=2, dim=2)
        corr = torch.matmul(t, t.permute(0, 2, 1))
        return _STE2.apply(corr - self.th.clamp(-0.9999, 0.9999))


class _RTAttn(nn.Module):
    def __init__(self, num_heads, node_dim, edge_dim):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = node_dim // num_heads
        self.proj_qkv_n = nn.Linear(node_dim, 3 * node_dim)
        self.proj_qkv_e = nn.Linear(edge_dim, 3 * node_dim)
        self.proj_o = nn.Linear(node_dim, node_dim)
        self.scale = 1.0 / math.sqrt(self.head_dim)

    def forward(self, node_cur, edge_features, n0=None, mask=None):
        B, N, _ = node_cur.shape
        H, Dh = self.num_heads, self.head_dim
        qkv_c = self.proj_qkv_n(node_cur).reshape(B, N, H, 3 * Dh).permute(0, 2, 1, 3)
        q_c, k_c, v_c = qkv_c.chunk(3, dim=-1)
        qkv_e = self.proj_qkv_e(edge_features).reshape(B, N, N, H, 3 * Dh).permute(0, 3, 1, 2, 4)
        q_e, k_e, v_e = qkv_e.chunk(3, dim=-1)

        if n0 is None:
            k_pair = k_c.unsqueeze(2) + k_e
            v_pair = v_c.unsqueeze(2) + v_e
        else:
            # 1-hop causal star: off-diagonal neighbors j != i use 0-hop n0[j]; diagonal j == i uses evolved node_cur[i]
            qkv_0 = self.proj_qkv_n(n0).reshape(B, N, H, 3 * Dh).permute(0, 2, 1, 3)
            _, k_0, v_0 = qkv_0.chunk(3, dim=-1)
            eye = torch.eye(N, dtype=torch.bool, device=node_cur.device)[None, None, :, :, None]
            k_base = torch.where(eye, k_c.unsqueeze(2).expand(B, H, N, N, Dh), k_0.unsqueeze(2).expand(B, H, N, N, Dh))
            v_base = torch.where(eye, v_c.unsqueeze(2).expand(B, H, N, N, Dh), v_0.unsqueeze(2).expand(B, H, N, N, Dh))
            k_pair = k_base + k_e
            v_pair = v_base + v_e

        q = q_c.unsqueeze(3) + q_e
        qk = (q * k_pair).sum(dim=-1) * self.scale  # (B, H, N, N)
        if mask is not None:
            qk = qk.masked_fill(~mask[:, None, :, :], float('-inf'))
        att = F.softmax(qk, dim=-1)
        out = (att.unsqueeze(-1) * v_pair).sum(dim=-2)  # (B, H, N, Dh)
        return self.proj_o(out.permute(0, 2, 1, 3).reshape(B, N, H * Dh))


class _RTLayer(nn.Module):
    def __init__(self, num_heads, node_dim, node_hidden_dim, edge_dim, edge_h1, edge_h2, dropout):
        super().__init__()
        self.attention_layer = _RTAttn(num_heads, node_dim, edge_dim)
        self.dropout = nn.Dropout(dropout)
        self.linear_net_n = nn.Sequential(nn.Linear(node_dim, node_hidden_dim), nn.ReLU(inplace=True), nn.Linear(node_hidden_dim, node_dim))
        self.norm1_n = nn.LayerNorm(node_dim)
        self.norm2_n = nn.LayerNorm(node_dim)
        self.linear_net1_e = nn.Sequential(nn.Linear(node_dim * 2 + edge_dim * 2, edge_h1), nn.ReLU(inplace=True), nn.Linear(edge_h1, edge_dim))
        self.linear_net2_e = nn.Sequential(nn.Linear(edge_dim, edge_h2), nn.ReLU(inplace=True), nn.Linear(edge_h2, edge_dim))
        self.norm1_e = nn.LayerNorm(edge_dim)
        self.norm2_e = nn.LayerNorm(edge_dim)

    def forward(self, node_features, edge_features, n0=None, e_rev_0=None, mask=None):
        B, N, D = node_features.shape
        node_features = self.norm1_n(node_features + self.dropout(self.attention_layer(node_features, edge_features, n0=n0, mask=mask)))
        node_features = self.norm2_n(node_features + self.dropout(self.linear_net_n(node_features)))

        if n0 is None:
            src = node_features.unsqueeze(1).expand(B, N, N, D)  # [b, i, j] = node[j]
            tgt = node_features.unsqueeze(2).expand(B, N, N, D)  # [b, i, j] = node[i]
            rev_e = edge_features.permute(0, 2, 1, 3)
        else:
            # Strict pairwise function of (ego i state, neighbor j 0-hop state): zero 3rd-agent relay!
            eye = torch.eye(N, dtype=torch.bool, device=node_features.device)[None, :, :, None]
            src = torch.where(eye, node_features.unsqueeze(1).expand(B, N, N, D), n0.unsqueeze(1).expand(B, N, N, D))
            tgt = node_features.unsqueeze(2).expand(B, N, N, D)
            rev_e = e_rev_0
        cat_e = torch.cat([edge_features, rev_e, src, tgt], dim=-1)
        edge_features = self.norm1_e(edge_features + self.dropout(self.linear_net1_e(cat_e)))
        edge_features = self.norm2_e(edge_features + self.dropout(self.linear_net2_e(edge_features)))
        if n0 is not None:
            cat_r = torch.cat([e_rev_0, edge_features, tgt, src], dim=-1)
            e_rev_0 = self.norm1_e(e_rev_0 + self.dropout(self.linear_net1_e(cat_r)))
            e_rev_0 = self.norm2_e(e_rev_0 + self.dropout(self.linear_net2_e(e_rev_0)))
            return node_features, edge_features, e_rev_0
        return node_features, edge_features


class _RTEncoder(nn.Module):
    def __init__(self, init_edges, num_heads, node_dim, node_hidden_dim, edge_dim, dropout, rel_pos_dim=0):
        super().__init__()
        self.init_edges = init_edges
        self.rel_pos_dim = rel_pos_dim
        self.layers = nn.ModuleList([_RTLayer(num_heads, node_dim, node_hidden_dim, edge_dim, node_hidden_dim, node_hidden_dim, dropout)])
        if init_edges:
            self.node2edge_mlp = _MartSubMLP(node_dim * 2 + rel_pos_dim, node_dim, (node_hidden_dim,))

    def forward(self, node_features, edge_features, n0=None, e_rev_0=None, mask=None, rel_pos=None):
        B, N, D = node_features.shape
        if self.init_edges:
            rec = node_features.unsqueeze(1).expand(B, N, N, D)
            snd = node_features.unsqueeze(2).expand(B, N, N, D)
            feats = [rec, snd, rel_pos] if (self.rel_pos_dim > 0 and rel_pos is not None) else [rec, snd]
            edge_features = self.node2edge_mlp(torch.cat(feats, dim=-1))
            if n0 is not None:
                e_rev_0 = edge_features.permute(0, 2, 1, 3).contiguous()
        for lyr in self.layers:
            if n0 is not None:
                node_features, edge_features, e_rev_0 = lyr(node_features, edge_features, n0=n0, e_rev_0=e_rev_0, mask=mask)
            else:
                node_features, edge_features = lyr(node_features, edge_features, mask=mask)
        return (node_features, edge_features, e_rev_0) if n0 is not None else (node_features, edge_features)


class _HRTAttn(nn.Module):
    def __init__(self, num_heads, node_dim, edge_dim):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = node_dim // num_heads
        self.proj_qkv_n = nn.Linear(node_dim, 3 * node_dim)
        self.proj_qkv_e = nn.Linear(edge_dim, 3 * node_dim)
        self.proj_o = nn.Linear(node_dim, node_dim)
        self.scale = 1.0 / math.sqrt(self.head_dim)

    def forward(self, node_cur, edge_cur, G, n0=None, e0_self=None, mask=None):
        B, N, _ = node_cur.shape
        H, Dh = self.num_heads, self.head_dim
        qkv_n = self.proj_qkv_n(node_cur).reshape(B, N, H, 3 * Dh).permute(0, 2, 1, 3)
        q_n, k_n, v_n = qkv_n.chunk(3, dim=-1)
        qkv_e = self.proj_qkv_e(edge_cur).reshape(B, N, H, 3 * Dh).permute(0, 2, 1, 3)
        q_e, k_e, v_e = qkv_e.chunk(3, dim=-1)

        if n0 is None:
            div = torch.sum(G, dim=1)[:, None, :, None].clamp(min=1e-6)
            gt = G.transpose(-2, -1)
            q = q_n + torch.einsum('bmn,bhnc->bhmc', gt, q_e) / div
            k = k_n + torch.einsum('bmn,bhnc->bhmc', gt, k_e) / div
            v = v_n + torch.einsum('bmn,bhnc->bhmc', gt, v_e) / div
            qk = torch.matmul(q, k.transpose(-2, -1)) * self.scale
            if mask is not None:
                qk = qk.masked_fill(~mask[:, None, :, :], float('-inf'))
            att = F.softmax(qk, dim=-1)
            out = torch.matmul(att, v)
        else:
            # 1-hop causal hypergraph star: ego i queries with (n_group[i] + e_group[i]); off-diag j in M[i] supplies 0-hop (n0[j] + e0_self[j])
            q = q_n + q_e
            qkv_n0 = self.proj_qkv_n(n0).reshape(B, N, H, 3 * Dh).permute(0, 2, 1, 3)
            _, k_n0, v_n0 = qkv_n0.chunk(3, dim=-1)
            qkv_e0 = self.proj_qkv_e(e0_self).reshape(B, N, H, 3 * Dh).permute(0, 2, 1, 3)
            _, k_e0, v_e0 = qkv_e0.chunk(3, dim=-1)
            k_self, v_self = k_n + k_e, v_n + v_e
            k_oth, v_oth = k_n0 + k_e0, v_n0 + v_e0
            eye = torch.eye(N, dtype=torch.bool, device=node_cur.device)[None, None, :, :, None]
            k_pair = torch.where(eye, k_self.unsqueeze(2).expand(B, H, N, N, Dh), k_oth.unsqueeze(2).expand(B, H, N, N, Dh))
            v_pair = torch.where(eye, v_self.unsqueeze(2).expand(B, H, N, N, Dh), v_oth.unsqueeze(2).expand(B, H, N, N, Dh))
            qk = (q.unsqueeze(3) * k_pair).sum(dim=-1) * self.scale
            qk = qk.masked_fill(~mask[:, None, :, :], float('-inf'))
            att = F.softmax(qk, dim=-1)
            out = (att.unsqueeze(-1) * v_pair).sum(dim=-2)

        return self.proj_o(out.permute(0, 2, 1, 3).reshape(B, N, H * Dh))


class _HRTLayer(nn.Module):
    def __init__(self, num_heads, node_dim, node_hidden_dim, edge_dim, edge_h1, edge_h2, dropout):
        super().__init__()
        self.node_attention_layer = _HRTAttn(num_heads, node_dim, edge_dim)
        self.dropout = nn.Dropout(dropout)
        self.linear_net_n = nn.Sequential(nn.Linear(node_dim, node_hidden_dim), nn.ReLU(inplace=True), nn.Linear(node_hidden_dim, node_dim))
        self.norm1_n = nn.LayerNorm(node_dim)
        self.norm2_n = nn.LayerNorm(node_dim)
        self.linear_net1_e = nn.Sequential(nn.Linear(node_dim + edge_dim, edge_h1), nn.ReLU(inplace=True), nn.Linear(edge_h1, edge_dim))
        self.linear_net2_e = nn.Sequential(nn.Linear(edge_dim, edge_h2), nn.ReLU(inplace=True), nn.Linear(edge_h2, edge_dim))
        self.norm1_e = nn.LayerNorm(edge_dim)
        self.norm2_e = nn.LayerNorm(edge_dim)

    def forward(self, node_features, edge_features, G, n0=None, e0_self=None, mask=None):
        node_features = self.norm1_n(node_features + self.dropout(
            self.node_attention_layer(node_features, edge_features, G, n0=n0, e0_self=e0_self, mask=mask)))
        node_features = self.norm2_n(node_features + self.dropout(self.linear_net_n(node_features)))

        div = torch.sum(G, dim=-1)[:, :, None].clamp(min=1e-6)
        if n0 is None:
            agg = torch.matmul(G, node_features) / div
        else:
            # Hyperedge i aggregates ego i's evolved node_features[i] + off-diagonal local group members' 0-hop n0[j]
            eye = torch.eye(G.shape[1], device=G.device).unsqueeze(0)
            g_off = G * (1.0 - eye)
            agg = (eye * G @ node_features + g_off @ n0) / div
        cat_e = torch.cat((edge_features, agg), dim=-1)
        edge_features = self.norm1_e(edge_features + self.dropout(self.linear_net1_e(cat_e)))
        edge_features = self.norm2_e(edge_features + self.dropout(self.linear_net2_e(edge_features)))
        return node_features, edge_features


class _HRTEncoder(nn.Module):
    def __init__(self, init_edges, num_heads, node_dim, node_hidden_dim, edge_dim, dropout):
        super().__init__()
        self.init_edges = init_edges
        self.layers = nn.ModuleList([_HRTLayer(num_heads, node_dim, node_hidden_dim, edge_dim, node_hidden_dim, node_hidden_dim, dropout)])
        if init_edges:
            self.node2edge_mlp = _MartSubMLP(node_dim, node_dim, (node_hidden_dim,))
            self.group_gen = _AdaptiveGroup()

    def forward(self, node_features, edge_features, G, n0=None, e0_self=None, mask=None, valid_ped=None):
        if self.init_edges:
            G = self.group_gen(node_features)
            eye = torch.eye(G.shape[1], device=G.device).unsqueeze(0)
            if n0 is not None:
                G = torch.maximum(G * mask.float(), eye)
                e0_self = self.node2edge_mlp(node_features)
            elif valid_ped is not None:
                vp = valid_ped.float()
                G = G * (vp[:, :, None] * vp[:, None, :]) + (1.0 - vp)[:, :, None] * eye
            div = torch.sum(G, dim=-1)[:, :, None].clamp(min=1e-6)
            edge_features = self.node2edge_mlp(torch.matmul(G, node_features) / div)
        for lyr in self.layers:
            node_features, edge_features = lyr(node_features, edge_features, G, n0=n0, e0_self=e0_self, mask=mask)
        return node_features, edge_features, G, e0_self


class _MartHead(nn.Module):
    def __init__(self, model_dim, dec_hidden, future_length=12):
        super().__init__()
        self.future_length = future_length
        self.decoder_mlp = _MartDecMLP(model_dim * 3, future_length * 2, (dec_hidden, dec_hidden // 2))

    def forward(self, final_feature):
        return self.decoder_mlp(final_feature).reshape(-1, self.future_length, 2)


class CausalMART(nn.Module):
    """Exact MART (ECCV 2024) parameter-identical module supporting mode in {'raw', 'rad3', 'cone', 'rad3_rel', 'cone_rel'}."""
    def __init__(self, mode='raw', num_layers=4, num_heads=8, model_dim=64, hidden_dim=128,
                 decoder_hidden_dim=128, dropout=0.0, sample_k=20, past_length=8, future_length=12,
                 r_near=3.0, r_cpa=2.0):
        super().__init__()
        self.mode = mode
        self.base_mode = mode[:-4] if mode.endswith('_rel') else mode
        self.use_rel_pos = mode.endswith('_rel')
        self.r_near = r_near
        self.r_cpa = r_cpa
        self.num_layers = num_layers
        self.model_dim = model_dim
        self.sample_k = sample_k
        self.past_length = past_length
        self.future_length = future_length

        self.input_fc = nn.Linear(2, model_dim)
        self.input_fc2 = nn.Linear(model_dim * past_length, model_dim)
        self.pos_encoder = _PosAgentEnc(model_dim, 0.1)

        rel_dim = (past_length * 2) if self.use_rel_pos else 0
        self.pair_encoders = nn.ModuleList([
            _RTEncoder(i == 0, num_heads, model_dim, hidden_dim, model_dim, dropout, rel_pos_dim=(rel_dim if i == 0 else 0))
            for i in range(num_layers)
        ])
        self.hyper_encoders = nn.ModuleList([
            _HRTEncoder(i == 0, num_heads, model_dim, hidden_dim, model_dim, dropout)
            for i in range(num_layers)
        ])
        for k in range(sample_k):
            self.add_module(f'head_{k}', _MartHead(model_dim, decoder_hidden_dim, future_length))

    def forward(self, x_abs, x_rel=None, valid_ped=None):
        if x_rel is None:
            x_rel = torch.zeros_like(x_abs)
            x_rel[:, :, 1:] = x_abs[:, :, 1:] - x_abs[:, :, :-1]
            x_rel[:, :, 0] = x_rel[:, :, 1]
        B, N, L, _ = x_abs.shape
        inp = x_rel.reshape(B * N, L, 2)
        fc = self.input_fc(inp)
        pos = self.pos_encoder(fc, num_a=B * N).reshape(B, N, L * self.model_dim)
        n_init = self.input_fc2(pos)
        rel_pos = (x_abs[:, None, :, :, :] - x_abs[:, :, None, :, :]).reshape(B, N, N, L * 2) if self.use_rel_pos else None

        if self.base_mode == 'raw':
            raw_mask = causal_mask_torch(x_abs, 'raw', valid_ped=valid_ped) if valid_ped is not None else None
            n_pair, e_pair = n_init, None
            n_grp, e_grp, G = n_init, None, None
            for i in range(self.num_layers):
                n_pair, e_pair = self.pair_encoders[i](n_pair, e_pair, mask=raw_mask, rel_pos=(rel_pos if i == 0 else None))
                n_grp, e_grp, G, _ = self.hyper_encoders[i](n_grp, e_grp, G, mask=raw_mask, valid_ped=valid_ped)
        else:
            mask = causal_mask_torch(x_abs, self.base_mode, valid_ped=valid_ped, r_near=self.r_near, r_cpa=self.r_cpa)
            n_pair, e_pair, e_rev_0 = n_init, None, None
            n_grp, e_grp, G, e0_self = n_init, None, None, None
            for i in range(self.num_layers):
                n_pair, e_pair, e_rev_0 = self.pair_encoders[i](
                    n_pair, e_pair, n0=n_init, e_rev_0=e_rev_0, mask=mask, rel_pos=(rel_pos if i == 0 else None))
                n_grp, e_grp, G, e0_self = self.hyper_encoders[i](n_grp, e_grp, G, n0=n_init, e0_self=e0_self, mask=mask)

        n_fin = torch.cat([n_init, n_pair, n_grp], dim=-1).reshape(B * N, -1)
        outs = [self._modules[f'head_{k}'](n_fin)[:, None] for k in range(self.sample_k)]
        rel_out = torch.cat(outs, dim=1).reshape(B, N, self.sample_k, self.future_length, 2)
        return torch.cumsum(rel_out, dim=3) + x_abs[:, :, [-1]].unsqueeze(2)


class MartTrainerRunner:
    ego_only = False

    def __init__(self, ds, mode, device, r_near=3.0, r_cpa=2.0, col_weight=0.0):
        self.ds = ds
        self.mode = mode
        self.device = device
        self.r_near = r_near
        self.r_cpa = r_cpa
        self.col_weight = col_weight
        self.lr = 0.001 if ds in ('eth', 'univ') else (0.0012 if ds in ('zara1', 'zara2') else 0.0018)
        self.net = CausalMART(mode=mode, r_near=r_near, r_cpa=r_cpa).to(device)

    @staticmethod
    def _pad_scenes_gpu(scenes, device):
        S = len(scenes)
        cnts = torch.tensor([len(o) for o, _ in scenes], dtype=torch.long)
        nmax = int(cnts.max().item())
        xa = torch.zeros((S, nmax, 8, 2), dtype=torch.float32)
        ya = torch.zeros((S, nmax, 12, 2), dtype=torch.float32)
        vp = torch.zeros((S, nmax), dtype=torch.bool)
        for i, (o, g) in enumerate(scenes):
            n = len(o)
            xa[i, :n] = o
            ya[i, :n] = g
            vp[i, :n] = True
        return xa.to(device), ya.to(device), vp.to(device), cnts.to(device)

    def train_fit(self, tr_scenes, va_scenes, epochs=200, batch_size=64, seed=0):
        seed_all(seed)
        self.net = CausalMART(mode=self.mode, r_near=self.r_near, r_cpa=self.r_cpa).to(self.device)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=1e-12)
        m1, m2 = max(1, int(epochs * 0.45)), max(2, int(epochs * 0.75))
        if epochs == 300:
            m1, m2 = 100, 200
        sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[m1, m2], gamma=0.5)

        xa_tr, ya_tr, vp_tr, cnt_tr = self._pad_scenes_gpu(tr_scenes, self.device)
        xa_va, ya_va, vp_va, cnt_va = self._pad_scenes_gpu(va_scenes, self.device)
        tot_va_peds = float(cnt_va.sum().item())

        best_val = 1e9
        best_ep = -1
        best_sd = copy.deepcopy(self.net.state_dict())
        rng = np.random.RandomState(seed + 1000)
        n_sc = len(tr_scenes)

        for ep in range(epochs):
            self.net.train()
            perm = torch.from_numpy(rng.permutation(n_sc)).to(self.device)
            n_full = (n_sc // batch_size) * batch_size or n_sc
            for b0 in range(0, n_full, batch_size):
                b_idx = perm[b0:b0 + batch_size]
                denom = float(len(b_idx))
                c_b = cnt_tr[b_idx]
                opt.zero_grad()
                for sub_mask in (c_b <= 10, (c_b > 10) & (c_b <= 24), c_b > 24):
                    if not sub_mask.any():
                        continue
                    s_idx = b_idx[sub_mask]
                    m_cap = int(cnt_tr[s_idx].max().item())
                    xb = xa_tr[s_idx, :m_cap]
                    yb = ya_tr[s_idx, :m_cap, None]
                    vb = vp_tr[s_idx, :m_cap]
                    yp = self.net(xb, valid_ped=vb)
                    per_ped = (yp - yb).norm(dim=-1).mean(dim=-1).amin(dim=-1)  # (Bs, m_cap)
                    per_sc = (per_ped * vb.float()).sum(dim=-1) / cnt_tr[s_idx].float()
                    if self.col_weight > 0.0 and m_cap >= 2:
                        mask_b = causal_mask_torch(xb, self.mode, valid_ped=vb, r_near=self.r_near, r_cpa=self.r_cpa)
                        eye_m = torch.eye(m_cap, dtype=torch.bool, device=self.device).unsqueeze(0)
                        pair_m = mask_b & (~eye_m) & vb[:, :, None] & vb[:, None, :]
                        col_sc = torch.zeros_like(per_sc)
                        if pair_m.any():
                            p_cnt = pair_m.float().sum(dim=(1, 2)).clamp(min=1.0)
                            for k0 in (0, 10):
                                yk = yp[:, :, k0:k0 + 10].permute(0, 2, 1, 3, 4)  # (Bs, 10, M, 12, 2)
                                d_sq = ((yk[:, :, :, None] - yk[:, :, None, :]) ** 2).sum(dim=-1)
                                d_min = torch.sqrt(d_sq + 1e-8).amin(dim=-1)  # (Bs, 10, M, M)
                                hinge = F.relu(0.25 - d_min) * pair_m[:, None].float()
                                col_sc = col_sc + hinge.sum(dim=(1, 2, 3)) / (20.0 * p_cnt)
                        per_sc = per_sc + self.col_weight * col_sc
                    (per_sc.sum() / denom).backward()
                opt.step()
            sched.step()

            if (ep + 1) % 5 == 0 or ep == epochs - 1 or ep < 3:
                self.net.eval()
                val_err = 0.0
                with torch.no_grad():
                    for sub_mask in (cnt_va <= 10, (cnt_va > 10) & (cnt_va <= 24), cnt_va > 24):
                        all_i = torch.nonzero(sub_mask, as_tuple=False).squeeze(-1)
                        if len(all_i) == 0:
                            continue
                        for a in range(0, len(all_i), 128):
                            si = all_i[a:a + 128]
                            mc = int(cnt_va[si].max().item())
                            yp = self.net(xa_va[si, :mc], valid_ped=vp_va[si, :mc])
                            pp = (yp - ya_va[si, :mc, None]).norm(dim=-1).mean(-1).amin(-1)
                            val_err += float((pp * vp_va[si, :mc].float()).sum().item())
                val_ade = val_err / max(tot_va_peds, 1.0)
                if val_ade < best_val:
                    best_val = val_ade
                    best_ep = ep
                    best_sd = copy.deepcopy(self.net.state_dict())

        self.net.load_state_dict(best_sd)
        self.net.eval()
        return dict(best_val_ade=float(best_val), best_epoch=int(best_ep), lr=self.lr,
                    n_params=int(sum(p.numel() for p in self.net.parameters())))

    @torch.no_grad()
    def _run_grouped(self, sub_scenes):
        self.net.eval()
        by_m = {}
        for idx_s, sc in enumerate(sub_scenes):
            by_m.setdefault(len(sc), []).append((idx_s, sc))
        out_all = [None] * len(sub_scenes)
        for m, items in by_m.items():
            for a in range(0, len(items), 128):
                chunk = items[a:a + 128]
                xa = torch.stack([sc for _, sc in chunk], 0).to(self.device)
                yp = self.net(xa).cpu()  # (B, M, 20, 12, 2)
                for b_i, (orig_idx, _) in enumerate(chunk):
                    out_all[orig_idx] = yp[b_i]
        return out_all

    @torch.no_grad()
    def _eval_ade(self, obs_list, gt_list):
        preds = self._run_grouped(obs_list)
        tot_err, tot_n = 0.0, 0
        for yp, gt in zip(preds, gt_list):
            # yp: (N, 20, 12, 2), gt: (N, 12, 2)
            ade_n = (yp - gt[:, None]).norm(dim=-1).mean(-1).amin(-1)
            tot_err += float(ade_n.sum().item())
            tot_n += len(gt)
        return tot_err / max(tot_n, 1)

    @torch.no_grad()
    def predict_scenes(self, obs_list, wrapper_mode='native'):
        if not obs_list:
            return []
        if wrapper_mode == 'native':
            preds = self._run_grouped(obs_list)
            return [p.permute(1, 0, 2, 3).contiguous() for p in preds]  # (20, N, 12, 2)
        flat_subs, map_back = [], []
        for obs in obs_list:
            idxs = ego_indices(obs.numpy(), wrapper_mode)
            map_back.append((len(flat_subs), len(idxs)))
            for idx in idxs:
                flat_subs.append(obs[idx])
        sub_preds = self._run_grouped(flat_subs)
        res = []
        for start, n in map_back:
            ego_p = torch.stack([sub_preds[start + i][0] for i in range(n)], 0)
            res.append(ego_p.permute(1, 0, 2, 3).contiguous())
        return res


# ==============================================================================
# 2. Causal Resonance (ICCV 2025): Exact Raw vs Native 1-hop Rad3 vs TTC-Cone
# ==============================================================================

def _patch_resonance_layer(rc_layer):
    """Patch ResonanceLayer / SocialCircleLayer to use rotation-safe explicit valid_mask with zeroed pad trajectories."""
    from resonance._resonance import ResonanceLayer
    if isinstance(rc_layer, ResonanceLayer):
        def _safe_forward(x_ego_2d, x_nei_2d):
            v_mask = getattr(rc_layer, '_cur_valid_mask', None)
            if v_mask is None:
                nei_mask = (x_nei_2d.norm(dim=-1).amax(dim=-1) < 1e5).to(torch.int32)
            else:
                nei_mask = v_mask.to(torch.int32)
            x_ego_pure = (x_ego_2d - x_ego_2d[..., -1:, :])[..., None, :, :]
            x_nei_safe = torch.where(nei_mask[..., None, None].bool(), x_nei_2d, torch.zeros_like(x_nei_2d))
            x_nei_pure = x_nei_safe - x_nei_safe[..., -1:, :]

            f_pack = rc_layer.tre(torch.concat([x_ego_pure, x_nei_pure], dim=-3))
            f_ego, f_nei = f_pack[..., :1, :, :], f_pack[..., 1:, :, :]
            f = torch.flatten(f_ego * f_nei, start_dim=-2, end_dim=-1)
            f_re = rc_layer.fc3(rc_layer.fc2(rc_layer.fc1(f)))

            p_nei = x_nei_safe[..., -1, :]
            f_distance = torch.norm(p_nei, dim=-1)
            f_angle = torch.atan2(p_nei[..., 0], p_nei[..., 1]) % (2 * np.pi)
            p_idx = (f_angle / (2 * np.pi / rc_layer.partitions)).to(torch.int32)
            p_idx = p_idx * nei_mask + (-1) * (1 - nei_mask)

            positions, re_partitions = [], []
            for _p in range(rc_layer.partitions):
                _m = (p_idx == _p).to(torch.float32)
                n = torch.sum(_m, dim=-1) + 0.0001
                positions.append(torch.stack([torch.sum(f_distance * _m, dim=-1) / n,
                                              torch.sum(f_angle * _m, dim=-1) / n], dim=-1))
                re_partitions.append(torch.sum(f_re * _m[..., None], dim=-2) / n[..., None])
            f_pos = rc_layer.ce(torch.stack(positions, dim=-2))
            re_matrix = torch.concat([torch.stack(re_partitions, dim=-2), f_pos], dim=-1)
            return re_matrix, f_re

        rc_layer.forward = _safe_forward


class ResonanceTrainerRunner:
    ego_only = False

    def __init__(self, ds, res_root, mode, device, r_near=3.0, r_cpa=2.0):
        install_minimal_shims()
        self.ds = ds
        self.res_root = os.path.abspath(res_root)
        self.mode = mode
        self.device = device
        self.r_near = r_near
        self.r_cpa = r_cpa
        self.max_ag = 50
        self._init_structure(seed=0)

    def _init_structure(self, seed=0):
        seed_all(seed)
        cwd_bak = os.getcwd()
        os.chdir(self.res_root)
        if self.res_root not in sys.path:
            sys.path.insert(0, self.res_root)
        try:
            import qpid  # noqa: F401
            import qpid.utils as _qu
            _qu.dir_check = lambda d: (os.makedirs(d, exist_ok=True) or d)
            import resonance  # noqa: F401
            from resonance.model import ResonanceStructure
            split_map = {'eth': 'eth', 'hotel': 'hotel', 'univ': 'univ13', 'zara1': 'zara1', 'zara2': 'zara2'}
            uniq_log = os.path.join(os.environ.get('RUNNER_TMP', '/tmp'), f'qpid_log_{os.getpid()}_{seed}_{self.ds}_{self.mode}')
            cli = [
                'main.py', '--model', 're', '--dataset', 'ETH-UCY', '--split', split_map[self.ds],
                '--obs_frames', '8', '--pred_frames', '12', '--feature_dim', '128', '--noise_depth', '16',
                '--Kc', '20', '--K', '1', '--K_train', '1', '--T', 'haar', '--Tr', 'haar',
                '--partitions', '8', '--interp', 'speed', '--lr', '0.0001', '--batch_size', '1000',
                '--output_pred_steps', '2_5_8_11',
                '--preprocess', '101' if self.ds == 'eth' else '100',
                '--log_dir', uniq_log,
                '--gpu', '0' if str(self.device).startswith('cuda') else '-1',
            ]
            st = ResonanceStructure(cli)
            st._device = torch.device(self.device)
            st.create_model()
            _patch_resonance_layer(st.model.rc)
            st.model.to(self.device)
            self.st = st
        finally:
            os.chdir(cwd_bak)

    def _pack_split(self, scenes, mask_mode, r_near=None, r_cpa=None):
        """Fast vectorized split packer -> (E: (M_tot,8,2), GT, N: (M_tot,K_nei,8,2), V: (M_tot,K_nei) bool, counts)."""
        rn = self.r_near if r_near is None else r_near
        rc = self.r_cpa if r_cpa is None else r_cpa
        egos, gts, idx_all, counts = [], [], [], []
        max_k = 1
        for item in scenes:
            obs, gt = item if isinstance(item, tuple) else (item, None)
            n = len(obs)
            counts.append(n)
            if mask_mode == 'raw':
                idxs = [[i] + [j for j in range(n) if j != i][:self.max_ag - 1] for i in range(n)]
            else:
                onp = obs.numpy()
                d_obs, _, _, in_cone = cone_mask_np(onp, r_near=rn, r_cpa=rc)
                allow = (d_obs <= rn) if mask_mode == 'rad3' else in_cone
                idxs = []
                for i in range(n):
                    nb = np.flatnonzero(allow[i])
                    nb = nb[nb != i]
                    if len(nb) > 1:
                        rel7 = onp[nb, 7] - onp[i, 7]
                        dl = np.hypot(rel7[:, 0], rel7[:, 1])
                        ord_nb = np.lexsort((np.round(rel7[:, 1], 5), np.round(rel7[:, 0], 5), np.round(dl, 5)))
                        nb = nb[ord_nb]
                    ix = [i] + nb[:self.max_ag - 1].tolist()
                    idxs.append(ix)
            max_k = max(max_k, max(len(ix) for ix in idxs))
            egos.append(obs)
            if gt is not None:
                gts.append(gt)
            idx_all.append((obs, idxs))

        tot = sum(counts)
        N_ten = torch.zeros((tot, max_k, 8, 2), dtype=torch.float32)
        V_ten = torch.zeros((tot, max_k), dtype=torch.bool)
        row = 0
        for obs, idxs in idx_all:
            for i, ix in enumerate(idxs):
                L = len(ix)
                N_ten[row, :L] = obs[ix] - obs[i, -1:, :]
                V_ten[row, :L] = True
                row += 1
        E_ten = torch.cat(egos, 0)
        GT_ten = torch.cat(gts, 0) if gts else None
        return E_ten, GT_ten, N_ten, V_ten, counts

    def train_fit(self, tr_scenes, va_scenes, epochs=200, batch_size=1000, seed=0):
        self._init_structure(seed=seed)
        model = self.st.model
        opt = torch.optim.Adam(model.parameters(), lr=1e-4)
        sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[max(1, int(epochs * 0.6)), max(2, int(epochs * 0.85))], gamma=0.5)

        E_tr, GT_tr, N_tr, V_tr, _ = self._pack_split(tr_scenes, self.mode)
        E_tr, GT_tr = E_tr.to(self.device), GT_tr.to(self.device)
        N_tr, V_tr = N_tr.to(self.device), V_tr.to(self.device)

        E_va, GT_va, N_va, V_va, _ = self._pack_split(va_scenes, self.mode)
        E_va_np = E_va.numpy()
        E_va, GT_va = E_va.to(self.device), GT_va.to(self.device)
        N_va, V_va = N_va.to(self.device), V_va.to(self.device)

        best_val = 1e9
        best_ep = -1
        best_sd = copy.deepcopy(model.state_dict())
        rng = np.random.RandomState(seed + 2000)
        n_tot = len(E_tr)

        for ep in range(epochs):
            model.train()
            perm = torch.from_numpy(rng.permutation(n_tot)).to(self.device)
            n_full = (n_tot // batch_size) * batch_size or n_tot
            for a in range(0, n_full, batch_size):
                idx = perm[a:a + batch_size]
                opt.zero_grad()
                vb = V_tr[idx]
                k_cap = max(1, int(vb.sum(dim=-1).max().item()))
                model.rc._cur_valid_mask = vb[:, :k_cap]
                yp = model.implement([E_tr[idx], N_tr[idx, :k_cap]], training=True)[0]  # (B, 20, 12, 2)
                gt_b = GT_tr[idx][:, None, :, :]
                loss = (yp - gt_b).norm(dim=-1).mean(dim=-1).amin(dim=-1).mean()
                if not torch.isnan(loss):
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    opt.step()
            sched.step()

            if (ep + 1) % 5 == 0 or ep == epochs - 1 or ep < 3:
                model.eval()
                orig_normal = torch.normal
                va_errs = []
                try:
                    with torch.no_grad():
                        for a in range(0, len(E_va), 2048):
                            sub_np = E_va_np[a:a + 2048]
                            c_idx = [0]

                            def _kn(mean=0, std=1, *, size=None, **kw):
                                c = c_idx[0]; c_idx[0] += 1
                                return keyed_randn(sub_np, tuple(size[1:]), call_id=c) * std + mean

                            torch.normal = _kn
                            model.rc._cur_valid_mask = V_va[a:a + 2048]
                            pr = model.implement([E_va[a:a + 2048], N_va[a:a + 2048]], training=False)[0]
                            va_errs.append((pr - GT_va[a:a + 2048, None]).norm(dim=-1).mean(-1).amin(-1))
                finally:
                    torch.normal = orig_normal
                val_ade = float(torch.cat(va_errs, 0).mean().item())
                if val_ade < best_val:
                    best_val = val_ade
                    best_ep = ep
                    best_sd = copy.deepcopy(model.state_dict())

        model.load_state_dict(best_sd)
        model.eval()
        return dict(best_val_ade=float(best_val), best_epoch=int(best_ep), lr=1e-4,
                    n_params=int(sum(p.numel() for p in model.parameters())))

    @torch.no_grad()
    def predict_scenes(self, obs_list, wrapper_mode='native'):
        if not obs_list:
            return []
        eff_mode = self.mode if wrapper_mode == 'native' else wrapper_mode
        rn, rc = (self.r_near, self.r_cpa) if wrapper_mode == 'native' else (3.0, 2.0)
        E, _, N, V, counts = self._pack_split(obs_list, eff_mode, r_near=rn, r_cpa=rc)
        model = self.st.model
        model.eval()
        obs_np_all = E.numpy()
        orig_normal = torch.normal
        outs = []
        try:
            for a in range(0, len(E), 1024):
                sub_np = obs_np_all[a:a + 1024]
                call_idx = [0]

                def _keyed_normal(mean=0, std=1, *, size=None, **kw):
                    c = call_idx[0]; call_idx[0] += 1
                    return keyed_randn(sub_np, tuple(size[1:]), call_id=c) * std + mean

                torch.normal = _keyed_normal
                model.rc._cur_valid_mask = V[a:a + 1024].to(self.device)
                pr = model.implement([E[a:a + 1024].to(self.device),
                                      N[a:a + 1024].to(self.device)], training=False)[0].cpu()
                outs.append(pr)
        finally:
            torch.normal = orig_normal
        P = torch.cat(outs, 0)  # (sum_N, 20, 12, 2)
        res, off = [], 0
        for c in counts:
            res.append(P[off:off + c].permute(1, 0, 2, 3).contiguous())
            off += c
        return res


# ==============================================================================
# 3. Unified IJCAI 2027 Full Evaluation Suite (Table 1 + Table 2 + MOT + OSC)
# ==============================================================================

def binned(x, key, bins):
    idx = np.digitize(key, bins) - 1
    return [dict(lo=float(bins[b]), hi=float(bins[b + 1]), n=int((idx == b).sum()),
                 mean=float(x[idx == b].mean()) if (idx == b).any() else None) for b in range(len(bins) - 1)]


@torch.no_grad()
def evaluate_full_sota(runner, te_scenes, do_osc=True):
    obs_list = [o for o, _ in te_scenes]
    osc_dev = torch.device(runner.device)

    # 1. Native single-pass prediction + wall-clock latency
    if torch.cuda.is_available() and str(runner.device).startswith('cuda'):
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    samp_list = runner.predict_scenes(obs_list, wrapper_mode='native')
    if torch.cuda.is_available() and str(runner.device).startswith('cuda'):
        torch.cuda.synchronize()
    native_ms = (time.perf_counter() - t0) * 1000.0 / max(len(obs_list), 1)

    # Measure O(N) wrapper latency on a representative 80-scene slice for direct O(1) vs O(N) comparison
    sub_slice = obs_list[:min(80, len(obs_list))]
    if torch.cuda.is_available() and str(runner.device).startswith('cuda'):
        torch.cuda.synchronize()
    tw0 = time.perf_counter()
    _ = runner.predict_scenes(sub_slice, wrapper_mode='cone')
    if torch.cuda.is_available() and str(runner.device).startswith('cuda'):
        torch.cuda.synchronize()
    wrap_ms = (time.perf_counter() - tw0) * 1000.0 / max(len(sub_slice), 1)

    ade_all, fde_all, cen_all = [], [], []
    ade_close, ade_app, coli_02, coli_app = [], [], [], []
    osc_keys = ('rel', 'rand', 'bin', 'osc1', 'osc2', 'osc2_anc', 'max')
    cols = {k: [] for k in osc_keys}
    cols_app = {k: [] for k in ('rel', 'osc2', 'osc2_anc')}
    jades = {k: [] for k in ('omin', 'rel', 'rand', 'osc2', 'osc2_anc', 'omax')}
    scene_w, osc_ms = [], []
    rng_shuf = torch.Generator().manual_seed(12345)

    for (obs, gt), s in zip(te_scenes, samp_list):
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
        d_fut_ng = np.where(excl_np, np.inf, np.linalg.norm(gt_np[:, None] - gt_np[None, :], axis=-1).min(-1))
        close_m = (d_fut_ng < 1.5).any(-1)
        app_m = ((d_obs > 3.0) & (d_fut_ng < 1.5)).any(-1)
        if close_m.any():
            ade_close.append(ade_w[close_m])
        if app_m.any():
            ade_app.append(ade_w[app_m])

        d_pred_cen = np.where(excl_np, np.inf, np.linalg.norm(pin_np[:, None] - pin_np[None, :], axis=-1).min(-1))
        ci02 = (d_pred_cen < 0.2).any(-1).astype(np.float32)
        coli_02.append(ci02)
        if app_m.any():
            coli_app.append(ci02[app_m])

        if do_osc:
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
                c2, _, _ = eval_coupling(H02, H04, Epair, sig, excl)
                cols[kname].append(c2)
                if kname in cols_app and app_m.any():
                    cols_app[kname].append(c2[app_m])
                if kname in jades:
                    jades[kname].append(jade_for_sigma(err_nk, sig))
            cols['rand'].append(np.mean([eval_coupling(H02, H04, Epair, sr, excl)[0] for sr in sig_rands], axis=0))
            jades['rand'].append(float(np.mean([jade_for_sigma(err_nk, sr) for sr in sig_rands])))
            jmin, jmax = oracle_jade_bounds(err_nk)
            jades['omin'].append(jmin); jades['omax'].append(jmax)
            scene_w.append(n)

    # 2. Idea 1 Locality Audit (up to 250 evenly strided N>=3 scenes)
    n3_all = [i for i, o in enumerate(obs_list) if len(o) >= 3]
    step_l = max(1, len(n3_all) // 250)
    n3_idx = n3_all[::step_l][:250]
    sub_obs, sub_meta = [], []
    for idx_sc in n3_idx:
        ob = obs_list[idx_sc]
        n = len(ob)
        r_step = max(1, n // 8)
        for rem in range(0, n, r_step):
            keep = [u for u in range(n) if u != rem]
            sub_obs.append(ob[keep]); sub_meta.append((idx_sc, rem, keep))
    sub_samps = runner.predict_scenes(sub_obs, wrapper_mode='native')
    ch_end, dd_min, ic_list, ic32_list = [], [], [], []
    rn_eval = getattr(runner, 'r_near', 3.0)
    rc_eval = getattr(runner, 'r_cpa', 2.0)
    base_m = runner.mode[:-4] if runner.mode.endswith('_rel') else runner.mode
    for (idx_sc, rem, keep), sp in zip(sub_meta, sub_samps):
        ob_b = obs_list[idx_sc].numpy()
        d_ob, _, _, in_c_active = cone_mask_np(ob_b, r_near=rn_eval, r_cpa=rc_eval)
        if base_m == 'rad3':
            in_c_active = (d_ob <= rn_eval)
        _, _, _, in_c32 = cone_mask_np(ob_b, r_near=3.0, r_cpa=2.0)
        pb = samp_list[idx_sc].mean(0).numpy()[keep, -1]
        ps = sp.mean(0).numpy()[:, -1]
        ch_end.append(np.linalg.norm(ps - pb, axis=-1))
        dd_min.append(np.linalg.norm(ob_b[keep] - ob_b[rem][None], axis=-1).min(-1))
        ic_list.append(in_c_active[keep, rem])
        ic32_list.append(in_c32[keep, rem])
    if ch_end:
        ch, dm, ic, ic32 = np.concatenate(ch_end), np.concatenate(dd_min), np.concatenate(ic_list), np.concatenate(ic32_list)
        near_v = float(ch[dm < 2.0].mean()) if (dm < 2.0).any() else None
        far_v = float(ch[dm > 5.0].mean()) if (dm > 5.0).any() else None
        locality = dict(
            n_pairs=int(len(ch)),
            near=near_v, far=far_v,
            far_over_near=float(far_v / near_v) if (near_v and near_v > 1e-6 and far_v is not None) else None,
            max_gt3=float(ch[dm > 3.0].max()) if (dm > 3.0).any() else 0.0,
            max_gt6=float(ch[dm > 6.0].max()) if (dm > 6.0).any() else 0.0,
            in_cone_mean=float(ch[ic].mean()) if ic.any() else None,
            out_cone_mean=float(ch[~ic].mean()) if (~ic).any() else 0.0,
            out_cone_max=float(ch[~ic].max()) if (~ic).any() else 0.0,
            out_cone_3_2_max=float(ch[~ic32].max()) if (~ic32).any() else 0.0,
            by_dist=binned(ch, dm, D_BINS),
        )
    else:
        locality = {}

    # 3. Permutation + Realistic MOT-Glitch Suite (ID-Switch, FOV-Drop, Ghost-FP)
    rng_m = np.random.RandomState(2027)
    cand_idx = n3_all[::max(1, len(n3_all) // 200)][:200]
    perm_obs, perm_meta = [], []
    drop_obs, drop_meta = [], []
    gh_obs, gh_meta = [], []
    offset_8m = torch.tensor([[[8.0, 8.0]]], dtype=torch.float32)  # (1, 1, 2)
    for idx_sc in cand_idx:
        ob = obs_list[idx_sc]
        n = len(ob)
        pm = rng_m.permutation(n)
        perm_obs.append(ob[pm]); perm_meta.append((idx_sc, pm))

        ob_np = ob.numpy()
        d_o, d_c, _, _ = cone_mask_np(ob_np, r_near=rn_eval, r_cpa=rc_eval)
        periph = [j for j in range(n) if ((d_o[:, j] > 5.0) & (d_c[:, j] > max(3.0, rc_eval))).any()]
        if periph:
            rj = int(periph[0])
            keep = [i for i in range(n) if i != rj]
            ego_ok = [u for u, orig_i in enumerate(keep) if d_o[orig_i, rj] > 5.0 and d_c[orig_i, rj] > max(3.0, rc_eval)]
            if ego_ok:
                drop_obs.append(ob[keep]); drop_meta.append((idx_sc, keep, ego_ok))

        ob_g = torch.cat([ob, ob[:1] + offset_8m], dim=0)
        d_og, _, _, g_cone = cone_mask_np(ob_g.numpy(), r_near=rn_eval, r_cpa=rc_eval)
        if base_m == 'rad3':
            g_cone = (d_og <= rn_eval)
        far_orig = [i for i in range(n) if not g_cone[i, n]]
        if far_orig:
            gh_obs.append(ob_g); gh_meta.append((idx_sc, n, far_orig))

    p_samps = runner.predict_scenes(perm_obs, wrapper_mode='native')
    psh = []
    for (idx_sc, pm), sp in zip(perm_meta, p_samps):
        inv = np.argsort(pm)
        psh.append(np.linalg.norm(sp.mean(0).numpy()[inv, -1] - samp_list[idx_sc].mean(0).numpy()[:, -1], axis=-1))
    psh_arr = np.concatenate(psh) if psh else np.zeros(1)

    dr_sh = []
    if drop_obs:
        d_samps = runner.predict_scenes(drop_obs, wrapper_mode='native')
        for (idx_sc, keep, ego_ok), sp in zip(drop_meta, d_samps):
            orig_i = [keep[u] for u in ego_ok]
            dr_sh.append(np.linalg.norm(sp.mean(0).numpy()[ego_ok, -1] - samp_list[idx_sc].mean(0).numpy()[orig_i, -1], axis=-1))
    dr_arr = np.concatenate(dr_sh) if dr_sh else None

    gh_sh = []
    if gh_obs:
        g_samps = runner.predict_scenes(gh_obs, wrapper_mode='native')
        for (idx_sc, n, far_orig), sp in zip(gh_meta, g_samps):
            gh_sh.append(np.linalg.norm(sp.mean(0).numpy()[:n][far_orig, -1] - samp_list[idx_sc].mean(0).numpy()[far_orig, -1], axis=-1))
    gh_arr = np.concatenate(gh_sh) if gh_sh else np.zeros(1)

    def _m(lst):
        if not lst:
            return None
        a = np.concatenate(lst) if isinstance(lst[0], np.ndarray) else np.asarray(lst, dtype=np.float64)
        return float(a.mean()) if len(a) else None

    out = dict(
        n_scenes=len(te_scenes), n_peds=int(sum(len(o) for o in obs_list)),
        ade_all=_m(ade_all), fde_all=_m(fde_all), cen_ade_all=_m(cen_all),
        ade_close=_m(ade_close), ade_approach=_m(ade_app),
        coli_02=_m(coli_02), coli_approach=_m(coli_app),
        native_ms_per_scene=float(native_ms), wrapper_ms_per_scene=float(wrap_ms),
        speedup_vs_wrapper=float(wrap_ms / max(native_ms, 1e-6)),
        perm_mean=float(psh_arr.mean()), perm_max=float(psh_arr.max()),
        mot=dict(
            id_switch_mean=float(psh_arr.mean()), id_switch_max=float(psh_arr.max()),
            fov_drop_mean=float(dr_arr.mean()) if dr_arr is not None else None,
            fov_drop_max=float(dr_arr.max()) if dr_arr is not None else None,
            ghost_fp_mean=float(gh_arr.mean()), ghost_fp_max=float(gh_arr.max()),
        ),
        locality=locality,
    )
    if do_osc and scene_w:
        w = np.asarray(scene_w, dtype=np.float64)
        out['osc'] = {
            **{f'cols_{k}': _m(cols[k]) for k in osc_keys},
            **{f'cols_app_{k}': _m(cols_app[k]) for k in cols_app},
            **{f'jade_{k}': float(np.average(jades[k], weights=w)) for k in jades},
            'osc2_ms_mean': float(np.mean(osc_ms)),
        }
    return out


# ==============================================================================
# 4. Rigorous Mathematical & Parity Selftests
# ==============================================================================

def selftest():
    install_minimal_shims()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'[SELFTEST] Running on device={dev}', flush=True)

    # Test 1: Exact state_dict & numerical parity between upstream MART and CausalMART(mode='raw')
    mart_repo = os.path.join(ROOT, 'repos_2025', 'MART_ECCV2024')
    if os.path.isdir(mart_repo):
        if mart_repo not in sys.path:
            sys.path.insert(0, mart_repo)
        try:
            import box  # noqa: F401
        except ImportError:
            bm = types.ModuleType('box')
            class Box(dict):
                __getattr__ = dict.get
                def __setattr__(self, k, v): self[k] = v
            bm.Box = Box
            sys.modules['box'] = bm
        from utils import load_config
        from models.mart import MART as OrigMART
        opts = load_config(os.path.join(mart_repo, 'configs', 'mart_eth_reproduce.yaml'))
        m_orig = OrigMART(opts).to(dev).eval()
        m_ours = CausalMART(mode='raw').to(dev).eval()
        m_ours.load_state_dict(m_orig.state_dict(), strict=True)
        xa = torch.randn(3, 5, 8, 2, device=dev)
        xr = torch.zeros_like(xa); xr[:, :, 1:] = xa[:, :, 1:] - xa[:, :, :-1]; xr[:, :, 0] = xr[:, :, 1]
        with torch.no_grad():
            y_orig = torch.cumsum(m_orig(xa, xr), dim=3) + xa[:, :, [-1]].unsqueeze(2)
            y_ours = m_ours(xa, xr)
        diff = float((y_orig - y_ours).abs().max().item())
        assert diff < 1e-5, f'Upstream MART parity failed: max_diff={diff}'
        print(f'[SELFTEST] 1/4 Upstream MART state_dict & forward parity OK (max_diff={diff:.2e}, params={sum(p.numel() for p in m_ours.parameters())})')

    # Test 2: Theorem 1 exactness on 4-layer CausalMART(mode='cone' vs 'rad3')
    # Ped 0 at (2.1, 0) moving +0.3/step; Ped 1 at 1.5m; Ped 2 head-on at x=5.7m closing fast (d_obs=3.6m > 3m, d_cpa=0.0m -> inside cone!);
    # Ped 3 at (2.1, 4.6m) linked via Ped 4 at (2.1, 2.4m) -> 2-hop trap!; Ped 5 at (25m, 25m) far bystander!
    ts = torch.arange(8, dtype=torch.float32)
    obs = torch.zeros(6, 8, 2)
    obs[0, :, 0] = 0.3 * ts
    obs[1, :, 0] = 0.3 * ts; obs[1, :, 1] = 1.5
    obs[2, :, 0] = 8.5 - 0.4 * ts
    obs[3, :, 0] = 2.1; obs[3, :, 1] = 4.6
    obs[4, :, 0] = 2.1; obs[4, :, 1] = 2.4
    obs[5, :, 0] = 25.0; obs[5, :, 1] = 25.0

    seed_all(7)
    mc = CausalMART(mode='cone').to(dev).eval()
    mr = CausalMART(mode='rad3').to(dev).eval()
    mr.load_state_dict(mc.state_dict(), strict=True)

    with torch.no_grad():
        pf_c = mc(obs[None].to(dev))[0]                  # (6, 20, 12, 2)
        p_no5_c = mc(obs[[0, 1, 2, 3, 4]][None].to(dev))[0]
        p_no3_c = mc(obs[[0, 1, 2, 4, 5]][None].to(dev))[0]  # tests ZERO 2-hop relay through Ped 4!
        p_no2_c = mc(obs[[0, 1, 3, 4, 5]][None].to(dev))[0]  # head-on approaching Ped 2 (>3m)!
        pm = [3, 0, 5, 2, 1, 4]
        inv = np.argsort(pm)
        p_perm_c = mc(obs[pm][None].to(dev))[0][inv]

        pf_r = mr(obs[None].to(dev))[0]
        p_no2_r = mr(obs[[0, 1, 3, 4, 5]][None].to(dev))[0]

    assert (pf_c[0] - p_no5_c[0]).abs().max().item() < 1e-6, 'MART-Cone leaked 25m bystander!'
    assert (pf_c[0] - p_no3_c[0]).abs().max().item() < 1e-6, 'MART-Cone leaked 2-hop relay at 4.6m across 4 layers!'
    assert (pf_c[0] - p_no2_c[0]).abs().max().item() > 1e-5, 'MART-Cone failed to respond to >3m head-on approaching ped!'
    assert (pf_c - p_perm_c).abs().max().item() < 1e-5, 'MART-Cone broke permutation equivariance!'
    assert (pf_r[0] - p_no2_r[0]).abs().max().item() < 1e-6, 'MART-Rad3 should be blind to >3m head-on ped!'
    print('[SELFTEST] 2/4 CausalMART 4-layer Theorem 1 (0 out-of-cone, 0 2-hop relay, 0 perm shift, >0 head-on) OK!')

    # Test 3: Theorem 1 exactness + rotation-bug immunity on Resonance (ICCV 2025)
    res_repo = os.path.join(ROOT, 'repos_2025', 'Resonance_ICCV2025')
    if os.path.isdir(res_repo):
        # Force a purely y-axis walking ego on 'eth' (preprocess='101' Rotate!) to stress-test our rotation-safe mask!
        obs_rot = obs.clone()
        obs_rot[0, :, 0] = -0.0099 * ts / 7.0
        obs_rot[0, :, 1] = 2.0 * ts / 7.0
        rr_c = ResonanceTrainerRunner('eth', res_repo, mode='cone', device=dev)
        s_full = rr_c.predict_scenes([obs_rot])[0]                  # (20, 6, 12, 2)
        s_no5 = rr_c.predict_scenes([obs_rot[[0, 1, 2, 3, 4]]])[0]
        s_no3 = rr_c.predict_scenes([obs_rot[[0, 1, 2, 4, 5]]])[0]
        s_perm = rr_c.predict_scenes([obs_rot[pm]])[0][:, inv]
        assert not torch.isnan(s_full).any(), 'NaN in Resonance under 90-deg rotation!'
        assert (s_full[:, 0] - s_no5[:, 0]).abs().max().item() < 1e-6, 'Resonance-Cone leaked 25m bystander!'
        assert (s_full[:, 0] - s_no3[:, 0]).abs().max().item() < 1e-6, 'Resonance-Cone leaked 4.6m non-approaching ped!'
        assert (s_full - s_perm).abs().max().item() < 1e-6, 'Resonance-Cone broke permutation equivariance!'
        print('[SELFTEST] 3/4 CausalResonance Theorem 1 + 90-deg rotation mask safety OK!')

    # Test 4: Exact padded-batch parity (forward + backward) + CausalMART relative edge (rad3_rel, cone_rel) + col_weight backward
    obs3 = obs[:3]
    for tmode in ('raw', 'cone', 'rad3_rel', 'cone_rel'):
        mt = CausalMART(mode=tmode).to(dev).eval()
        xa_p, _, vp_p, _ = MartTrainerRunner._pad_scenes_gpu([(obs3, torch.zeros(3, 12, 2)), (obs, torch.zeros(6, 12, 2))], dev)
        with torch.no_grad():
            y_pad = mt(xa_p, valid_ped=vp_p)
            y_0 = mt(obs3[None].to(dev))[0]
            y_1 = mt(obs[None].to(dev))[0]
        assert (y_pad[0, :3] - y_0).abs().max().item() < 1e-5, f'Padded parity failed ({tmode}, N=3)'
        assert (y_pad[1, :6] - y_1).abs().max().item() < 1e-5, f'Padded parity failed ({tmode}, N=6)'

    # Test 5: Theorem 1 + translation invariance + collision-hinge backward on cone_rel / rad3_rel
    mcr = CausalMART(mode='cone_rel').to(dev).eval()
    mrr = CausalMART(mode='rad3_rel').to(dev).eval()
    mrr.load_state_dict(mcr.state_dict(), strict=True)
    shift = torch.tensor([13.7, -9.2]).view(1, 1, 2)
    with torch.no_grad():
        yr_c = mcr(obs[None].to(dev))[0]
        yr_no5 = mcr(obs[[0, 1, 2, 3, 4]][None].to(dev))[0]
        yr_no3 = mcr(obs[[0, 1, 2, 4, 5]][None].to(dev))[0]
        yr_no2 = mcr(obs[[0, 1, 3, 4, 5]][None].to(dev))[0]
        yr_perm = mcr(obs[pm][None].to(dev))[0][inv]
        yr_sh = mcr((obs + shift)[None].to(dev))[0] - shift.to(dev)[None, :, None, :].squeeze(0)
        yr_rad_no2 = mrr(obs[[0, 1, 3, 4, 5]][None].to(dev))[0]
        yr_rad_f = mrr(obs[None].to(dev))[0]
    assert (yr_c[0] - yr_no5[0]).abs().max().item() < 1e-6, 'MART-ConeRel leaked 25m bystander!'
    assert (yr_c[0] - yr_no3[0]).abs().max().item() < 1e-6, 'MART-ConeRel leaked 2-hop relay!'
    assert (yr_c[0] - yr_no2[0]).abs().max().item() > 1e-5, 'MART-ConeRel failed to respond to head-on!'
    assert (yr_c - yr_perm).abs().max().item() < 1e-5, 'MART-ConeRel broke permutation equivariance!'
    assert (yr_c - yr_sh).abs().max().item() < 1e-4, 'MART-ConeRel broke translation equivariance!'
    assert (yr_rad_f[0] - yr_rad_no2[0]).abs().max().item() < 1e-6, 'MART-Rad3Rel leaked >3m agent!'

    # Verify 1-step train_fit with col_weight=0.5 produces finite gradients & finite loss
    tr_smoke = [(obs[:4], torch.zeros(4, 12, 2)), (obs, torch.zeros(6, 12, 2))]
    rm_col = MartTrainerRunner('eth', 'cone_rel', dev, col_weight=0.5)
    fit_col = rm_col.train_fit(tr_smoke, tr_smoke, epochs=2, batch_size=2, seed=0)
    assert math.isfinite(fit_col['best_val_ade']), f'NaN/Inf val ADE under col_weight=0.5: {fit_col}'
    print('[SELFTEST] 4/4 & 5/5 Padded parity, cone_rel/rad3_rel invariance & col_weight backward PASSED!')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--eth-root', default=os.path.join(os.path.dirname(ROOT), 'datasets_eth_hotels_'))
    ap.add_argument('--res-root', default=os.path.join(ROOT, 'repos_2025', 'Resonance_ICCV2025'))
    ap.add_argument('--arch', choices=['mart', 'resonance'], default='mart')
    ap.add_argument('--mode', choices=['raw', 'rad3', 'cone', 'rad3_rel', 'cone_rel'], default='cone')
    ap.add_argument('--ds', choices=['eth', 'hotel', 'univ', 'zara1', 'zara2'], default='eth')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=200)
    ap.add_argument('--r-near', type=float, default=3.0)
    ap.add_argument('--r-cpa', type=float, default=2.0)
    ap.add_argument('--col-weight', type=float, default=0.0)
    ap.add_argument('--tag', default='')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--no-osc', action='store_true')
    ap.add_argument('--strict-imports', action='store_true')
    ap.add_argument('--out', default='')
    a = ap.parse_args()

    if a.strict_imports:
        install_strict_import_sandbox([a.res_root])
        install_minimal_shims(force_all=True)

    if a.selftest:
        selftest()
        return

    assert a.out, '--out is required'
    os.makedirs(a.out, exist_ok=True)
    t_start = time.time()
    tr = load_eth_split(a.eth_root, a.ds, 'train')
    va = load_eth_split(a.eth_root, a.ds, 'val')
    te = load_eth_split(a.eth_root, a.ds, 'test')
    print(f'[{a.arch.upper()}-{a.mode.upper()} | {a.ds} s{a.seed} R={a.r_near} Rc={a.r_cpa} cw={a.col_weight}] scenes train={len(tr)} val={len(va)} test={len(te)} dev={a.device}', flush=True)

    if a.arch == 'mart':
        runner = MartTrainerRunner(a.ds, a.mode, a.device, r_near=a.r_near, r_cpa=a.r_cpa, col_weight=a.col_weight)
        fit_info = runner.train_fit(tr, va, epochs=a.epochs, batch_size=64, seed=a.seed)
        torch.save(runner.net.state_dict(), os.path.join(a.out, 'val_best.pt'))
    else:
        runner = ResonanceTrainerRunner(a.ds, a.res_root, a.mode, a.device, r_near=a.r_near, r_cpa=a.r_cpa)
        fit_info = runner.train_fit(tr, va, epochs=a.epochs, batch_size=1000, seed=a.seed)
        torch.save(runner.st.model.state_dict(), os.path.join(a.out, 'val_best.pt'))

    train_s = time.time() - t_start
    t_ev = time.time()
    metrics = evaluate_full_sota(runner, te, do_osc=(not a.no_osc))
    eval_s = time.time() - t_ev

    res = dict(
        arch=a.arch, mode=a.mode, tag=a.tag or f'{a.arch}_{a.mode}', ds=a.ds, seed=a.seed, epochs=a.epochs,
        r_near=a.r_near, r_cpa=a.r_cpa, col_weight=a.col_weight,
        train_sec=round(train_s, 2), eval_sec=round(eval_s, 2),
        **fit_info, **metrics,
    )
    with open(os.path.join(a.out, 'result.json'), 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=1)
    print(f"[DONE {a.arch}-{a.mode} {a.ds} s{a.seed}] valADE={fit_info['best_val_ade']:.4f}@ep{fit_info['best_epoch']} | "
          f"testADE={metrics['ade_all']:.4f} appADE={metrics['ade_approach']:.4f} | "
          f"OutConeMax={metrics['locality'].get('out_cone_max',0):.6f} PermMax={metrics['perm_max']:.6f} "
          f"GhostFP={metrics['mot']['ghost_fp_mean']:.6f} | "
          f"train={train_s:.1f}s eval={eval_s:.1f}s", flush=True)


if __name__ == '__main__':
    main()
