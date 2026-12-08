"""Direction 1 pilot on ETH/UCY using released and optional retrained checkpoints."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "colab/wave2025"))
from run_wave2025 import (
    ALL_DS, clean_repo_modules, install_shims, load_eth_ucy_scenes, make_runner,
    solve_ttc_osc_anchor,
)
from wrap_utils import detect_groups_np, eval_coupling, solve_ttc_osc, ttc_osc_costs
from perturbations import build_cases
from report import write_reports

MODELS = ("Resonance", "MART", "MoFlow")
MODES = ("raw", "rad3", "cone")
COUPLINGS = ("gt", "raw", "random", "gt_oracle", "hungarian_1", "hsc_2")
K = 20


def ade(samples, gt):
    return (samples - gt).norm(dim=-1).mean(dim=-1)


def predict(predictor, observations):
    predictions = predictor(observations)
    if len(predictions) != len(observations):
        raise RuntimeError("Predictor returned the wrong number of windows")
    for pred, obs in zip(predictions, observations):
        if pred.shape != (K, len(obs), 12, 2) or not torch.isfinite(pred).all():
            raise RuntimeError(f"Invalid prediction for {len(obs)} agents: {tuple(pred.shape)}")
    return predictions


def score_col_s(scenes, predictions, seed):
    rng = torch.Generator().manual_seed(seed)
    totals = {key: 0.0 for key in COUPLINGS}
    agents = 0
    for (obs, gt), samples in zip(scenes, predictions):
        n = len(gt)
        excl = torch.from_numpy(detect_groups_np(obs.numpy())) | torch.eye(n, dtype=torch.bool)
        gt_dist = (gt[:, None] - gt[None, :]).norm(dim=-1).amin(dim=-1)
        totals["gt"] += int(((gt_dist < 0.2) & ~excl).any(dim=1).sum())

        costs, h02, h04, energy = ttc_osc_costs(samples, obs[:, -1])
        orderings = {
            "raw": torch.arange(K).repeat(n, 1),
            "gt_oracle": torch.argsort(ade(samples, gt).T, dim=1, stable=True),
            "hungarian_1": solve_ttc_osc(costs, excl, sweeps=1),
            "hsc_2": solve_ttc_osc_anchor(costs, excl, sweeps=2),
        }
        for key, ordering in orderings.items():
            totals[key] += float(eval_coupling(h02, h04, energy, ordering, excl)[0].sum(dtype=np.float64))
        for _ in range(5):
            ordering = torch.stack([torch.randperm(K, generator=rng) for _ in range(n)])
            totals["random"] += float(eval_coupling(h02, h04, energy, ordering, excl)[0].sum(dtype=np.float64)) / 5
        agents += n
    return {"n_agents": agents, "sum_by_coupling": totals}


def score_perturbations(predictor, observations, gt, cases, batch_scenes):
    results = []
    for (noise, severity), rows in cases.items():
        clean_sum = corrupted_sum = shift_max = 0.0
        worse_05 = worse_10 = changed = 0
        for start in range(0, len(rows), batch_scenes):
            batch = rows[start:start + batch_scenes]
            # Pair clean/corrupt forwards in the same call. The runners key sample noise on the ego history.
            preds = predict(predictor, [observations[row.scene] for row in batch] + [row.obs for row in batch])
            before = torch.stack([pred[:, row.focal] for row, pred in zip(batch, preds[:len(batch)])], dim=1)
            after = torch.stack([pred[:, row.corrupted_index]
                                 for row, pred in zip(batch, preds[len(batch):])], dim=1)
            targets = torch.stack([gt[row.scene][row.focal] for row in batch])
            clean_min = ade(before, targets).amin(dim=0)
            corrupted_min = ade(after, targets).amin(dim=0)
            delta = corrupted_min - clean_min
            shift = (after - before).norm(dim=-1).amax(dim=(0, 2))
            clean_sum += clean_min.double().sum().item()
            corrupted_sum += corrupted_min.double().sum().item()
            worse_05 += int((delta > 0.05).sum())
            worse_10 += int((delta > 0.10).sum())
            changed += int((shift > 1e-4).sum())
            shift_max = max(shift_max, shift.max().item())
        results.append(dict(noise=noise, severity=severity, n=len(rows), n_windows=len(observations),
                            edited_tracks=sum(row.edited_tracks for row in rows), clean_sum=clean_sum,
                            corrupted_sum=corrupted_sum, worse_05=worse_05, worse_10=worse_10,
                            shift_max_m=shift_max, shifted_over_0_1mm=changed))
    return results


def load_retrained(model, split, mode, repos, checkpoint, device):
    sys.path.insert(0, str(ROOT / "src"))
    from train_sota_2025 import MartTrainerRunner, ResonanceTrainerRunner

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if model == "MART":
        runner = MartTrainerRunner(split, mode, device)
        network = runner.net
    else:
        # QPID uses RUNNER_TMP for per-process logs and creates the base folder itself.
        runner = ResonanceTrainerRunner(split, repos / "Resonance_ICCV2025", mode, device)
        network = runner.st.model
    network.load_state_dict(state, strict=True)
    network.eval()
    return runner


def checkpoint_map(root, splits):
    files = {}
    for model in ("MART", "Resonance"):
        for split in splits:
            for mode in MODES:
                name = f"{split}_{model.lower()}_{mode}_s0"
                matches = list(root.glob(f"**/{name}/val_best.pt"))
                if len(matches) != 1:
                    raise ValueError(f"Expected one checkpoint for {name} under {root}; found {len(matches)}")
                files[model, split, mode] = matches[0]
    return files


def evaluate_group(model, split, weights, scenes, fmean, cases, repos, device, seed, batch_scenes):
    fit = "released" if weights is None else "retrained_s0"
    print(f"[{split} / {model} / {fit}] {len(scenes)} windows", flush=True)
    observations, gt = zip(*scenes)
    roots = [str(path) for path in repos.iterdir() if path.is_dir()]
    base_cwd = Path.cwd()
    runner = None
    output = []
    try:
        if weights is None:
            runner = make_runner(model, split, str(repos), fmean, device)
            if not runner.available:
                raise FileNotFoundError(f"Missing {model} weights for {split}; run setup_pilot.py first")
        for mode in MODES:
            started = time.monotonic()
            if weights is not None:
                runner = load_retrained(model, split, mode, repos, weights[model, split, mode], device)
            # Keep the control model's own clean/perturbed forwards in raw mode. The runner is
            # ego-only and ignores mode, so the other two mode rows follow from the same scores.
            if model == "MoFlow" and mode != "raw":
                output.append(dict(output[0], mode=mode))
                continue
            predictor = lambda obs: runner.predict_scenes(obs, mode if weights is None else "native")
            clean = []
            for start in range(0, len(scenes), batch_scenes):
                clean.extend(predict(predictor, observations[start:start + batch_scenes]))
            scores = score_perturbations(predictor, observations, gt, cases, batch_scenes)
            clean_ade_sum = sum(ade(pred, target).amin(dim=0).double().sum().item()
                                for pred, target in zip(clean, gt))
            coupling = score_col_s(scenes, clean, seed)
            output.append(dict(model=model, split=split, weights=fit, mode=mode, n_windows=len(scenes),
                               clean_ade_sum=clean_ade_sum, part_a=scores, part_b=coupling))
            print(f"  {mode}: minADE20={clean_ade_sum / coupling['n_agents']:.4f} m, "
                  f"{time.monotonic() - started:.1f}s", flush=True)
    finally:
        os.chdir(base_cwd)
        clean_repo_modules(roots)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eth-root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--splits", nargs="+", choices=ALL_DS, default=ALL_DS)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--max-scenes", type=int, default=0, help="Smoke test only; 0 uses all windows")
    parser.add_argument("--batch-scenes", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--retrained-root", type=Path, help="Optional directory containing seed-0 val_best.pt files")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    repos = ROOT / "repos_2025"
    if min(args.max_scenes, args.seed) < 0 or args.batch_scenes < 1:
        parser.error("Seed and max-scenes must be nonnegative; batch-scenes must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Select a GPU runtime or pass --device cpu")
    eth_root = args.eth_root.resolve()
    out = args.out.resolve()
    retrained = args.retrained_root.resolve() if args.retrained_root else None
    weights = checkpoint_map(retrained, args.splits) if retrained else None
    if retrained:
        os.environ["RUNNER_TMP"] = str(out / "qpid_logs")

    install_shims()
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    revision = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    config = {"splits": list(dict.fromkeys(args.splits)), "models": list(dict.fromkeys(args.models)),
              "max_scenes": args.max_scenes, "seed": args.seed, "k": K, "revision": revision,
              "device": args.device, "batch_scenes": args.batch_scenes,
              "retrained_root": str(retrained) if retrained else None}
    result = {"config": config, "groups": []}
    path = out / "pilot_results.json"
    if path.exists():
        if not args.resume:
            parser.error("Output exists. Pass --resume or use a different --out")
        result = json.loads(path.read_text(encoding="utf-8"))
        if result["config"] != config:
            parser.error("Resume parameters differ from the existing run. Use a different --out")

    completed = {(row["model"], row["split"], row["weights"])
                 for row in result["groups"] if row["mode"] == "cone"}
    for index, split in enumerate(ALL_DS):
        if split not in config["splits"]:
            continue
        scenes, fmean = load_eth_ucy_scenes(eth_root, split)
        if not scenes:
            raise ValueError(f"No usable windows for {split}")
        if 0 < args.max_scenes < len(scenes):
            positions = np.linspace(0, len(scenes) - 1, args.max_scenes, dtype=int)
            scenes = [scenes[position] for position in positions]
        seed = args.seed + index * 10007
        cases = build_cases(scenes, seed)
        for model in config["models"]:
            variants = [("released", None)]
            if weights is not None and model != "MoFlow":
                variants.append(("retrained_s0", weights))
            for fit, checkpoints in variants:
                if (model, split, fit) in completed:
                    continue
                result["groups"].extend(evaluate_group(
                    model, split, checkpoints, scenes, fmean, cases, repos, args.device, seed, args.batch_scenes
                ))
                write_reports(result, out)
    write_reports(result, out)


if __name__ == "__main__":
    main()
