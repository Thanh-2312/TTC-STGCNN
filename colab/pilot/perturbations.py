"""Focal-agent perturbations restricted to outside its kinematic neighborhood."""
from dataclasses import dataclass

import numpy as np
import torch

from wrap_utils import cone_mask_np

CONDITIONS = (
    ("S1", "ghost_1"), ("S1", "ghost_2"), ("S1", "ghost_4"), ("S1", "ghost_8"),
    ("S2", "jump_1x1m"), ("S2", "jump_2x3m"), ("S3", "crop_5m"),
)


@dataclass(frozen=True)
class Case:
    scene: int
    focal: int
    obs: torch.Tensor
    corrupted_index: int
    edited_tracks: int


def outside(obs, focal, candidates, radius):
    """Focal row of cone_mask_np with the protocol's additional distance cutoff."""
    d_obs, _, _, in_cone = cone_mask_np(np.concatenate((obs[focal:focal + 1], candidates)))
    return (d_obs[0, 1:] > radius) & ~in_cone[0, 1:]


def ghosts(obs, focal, rng):
    tracks = []
    for index in range(8):
        # A parallel fallback supplies all severities even for a fast-moving focal agent.
        for attempt in range(33):
            angle = rng.uniform(0, 2 * np.pi)
            direction = np.array([np.cos(angle), np.sin(angle)])
            offset = rng.uniform(6.2, 14.5) * direction
            if index % 2 == 0 or attempt == 32:
                candidate = obs[focal] + offset
            else:
                candidate = obs[focal, -1] + offset + rng.normal(0, 0.08, size=(8, 2))
            candidate = candidate.astype(np.float32)
            if outside(obs, focal, candidate[None], 6.0)[0]:
                tracks.append(candidate)
                break
        else:
            raise RuntimeError("Could not generate an outside-neighborhood ghost")
    return np.stack(tracks)


def jump(obs, focal, candidates, count, magnitude, rng):
    if len(candidates) < count:
        return None
    corrupted = obs.copy()
    changed = 0
    for track in candidates:
        angles = rng.uniform(0, 2 * np.pi, size=16)
        offsets = magnitude * np.stack((np.cos(angles), np.sin(angles)), axis=-1)
        variants = np.broadcast_to(obs[track], (len(angles), 8, 2)).copy()
        # Simulate an ID/location jump in the last 2–4 observed frames.
        variants[:, -int(rng.integers(2, 5)):] += offsets[:, None, :]
        valid = np.flatnonzero(outside(obs, focal, variants, 3.0))
        if valid.size:
            corrupted[track] = variants[valid[0]]
            changed += 1
            if changed == count:
                return corrupted
    return None


def build_cases(scenes, seed):
    cases = {condition: [] for condition in CONDITIONS}
    for scene, (original, _) in enumerate(scenes):
        obs = original.numpy()
        rng = np.random.default_rng(np.random.SeedSequence([seed, scene]))
        focal = int(rng.integers(len(obs)))
        d_obs, _, _, in_cone = cone_mask_np(obs)
        fake = ghosts(obs, focal, rng)
        for count in (1, 2, 4, 8):
            corrupted = np.concatenate((obs, fake[:count]))
            cases["S1", f"ghost_{count}"].append(Case(scene, focal, torch.from_numpy(corrupted), focal, count))

        far = rng.permutation(np.flatnonzero((d_obs[focal] > 6.0) & ~in_cone[focal]))
        for count, magnitude in ((1, 1), (2, 3)):
            corrupted = jump(obs, focal, far, count, magnitude, rng)
            if corrupted is not None:
                cases["S2", f"jump_{count}x{magnitude}m"].append(
                    Case(scene, focal, torch.from_numpy(corrupted), focal, count)
                )

        keep = ~((d_obs[focal] > 5.0) & ~in_cone[focal])
        if not keep.all():
            remapped = int(keep[:focal].sum())
            cases["S3", "crop_5m"].append(Case(scene, focal, original[keep], remapped, int((~keep).sum())))
    return cases
