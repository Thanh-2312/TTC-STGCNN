"""Kinematic and static ego-neighborhood selection used by the SDD comparison."""
import math
import numpy as np



GROUP_VEL_THRESH = 0.05
GROUP_DIST_THRESH = 0.7


def detect_groups_np(obs):
    """obs: (N, 8, 2) world meters -> (N, N) bool symmetric mask of co-walking group pairs (same thresholds as metrics.py)."""
    N = len(obs)
    if N < 2:
        return np.zeros((N, N), dtype=bool)
    vel = np.zeros_like(obs)
    vel[:, 1:] = obs[:, 1:] - obs[:, :-1]
    vij = np.linalg.norm(vel[:, None] - vel[None, :], axis=-1).mean(-1)
    xij = np.linalg.norm(obs[:, None] - obs[None, :], axis=-1).mean(-1)
    gm = (vij < GROUP_VEL_THRESH) & (xij < GROUP_DIST_THRESH)
    np.fill_diagonal(gm, False)
    return gm


def cone_mask_np(obs, r_near=3.0, r_cpa=2.0, horizon=12.0):
    """obs: (N, 8, 2) world meters -> (d_obs (N,N), d_cpa (N,N), t_star (N,N), in_cone (N,N) bool).
    Uses 3-step smoothed velocity v_bar = (x(7) - x(4)) / 3 to suppress 2.5 Hz annotation jitter."""
    obs = np.asarray(obs, dtype=np.float64)
    d_obs = np.linalg.norm(obs[:, None] - obs[None, :], axis=-1).min(-1)
    v_bar = (obs[:, 7] - obs[:, 4]) / 3.0
    dx = obs[None, :, 7] - obs[:, None, 7]
    dv = v_bar[None, :] - v_bar[:, None]
    vsq = (dv ** 2).sum(-1)
    t_star = np.clip(-(dx * dv).sum(-1) / np.maximum(vsq, 1e-6), 0.0, horizon)
    d_cpa = np.linalg.norm(dx + t_star[..., None] * dv, axis=-1)
    in_cone = (d_obs <= r_near) | (d_cpa <= r_cpa)
    np.fill_diagonal(in_cone, True)
    return d_obs, d_cpa, t_star, in_cone


def ego_indices(obs, mode='cone', r_near=3.0, r_cpa=2.0):
    """Return list of N index lists [idx_0, ..., idx_{N-1}]. Each idx_i has ego i at slot 0 and remaining neighbors in
    mode ('rad3', 'cone', 'inf') sorted canonically by relative geometry around ego i (invariant to input track order)."""
    obs = np.asarray(obs, dtype=np.float64)
    N = len(obs)
    if mode == 'inf':
        allow = np.ones((N, N), dtype=bool)
    else:
        d_obs, _, _, in_cone = cone_mask_np(obs, r_near=r_near, r_cpa=r_cpa)
        allow = (d_obs <= r_near) if mode == 'rad3' else in_cone
    out = []
    for i in range(N):
        nbrs = [j for j in range(N) if j != i and allow[i, j]]
        if len(nbrs) > 1:
            def _key(j):
                rel = obs[j] - obs[i]
                dx, dy = float(rel[7, 0]), float(rel[7, 1])
                return (round(math.hypot(dx, dy), 6), round(dx, 6), round(dy, 6),
                        tuple(np.round(rel.ravel(), 5).tolist()))
            nbrs.sort(key=_key)
        out.append([i] + nbrs)
    return out
