#!/usr/bin/env python
"""Train the ego-centric behavior cloning policy on logged Argoverse 2 driving.

Each training sample takes a logged timestep t as the current time. The inputs are the
ego-centric features at t, built only from states up to t, and the target is the logged ego
path over the next 3.0 s (30 steps) in the ego frame at t. The trained weights are exported to
``.npz`` for the pure-NumPy inference used in closed-loop evaluation.

Example:
    python scripts/train_policy.py --train-dir data/av2/train --dev-dir data/av2/dev \
        --out checkpoints/policy.npz --epochs 20
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from shield_plan.data.av2 import find_scenario_dirs, load_scenario  # noqa: E402
from shield_plan.data.schema import COLLISION_OBJECT_TYPES, Scenario  # noqa: E402
from shield_plan.planners.features import (  # noqa: E402
    FEATURE_DIM,
    OUTPUT_STEPS,
    EgoHistory,
    build_features,
    to_ego_frame,
)
from shield_plan.planners.learned import (  # noqa: E402
    WAYPOINT_SCALE,
    build_torch_model,
    forward_numpy,
    parameter_count,
    save_parameters,
)
from shield_plan.planners.route import build_route  # noqa: E402
from shield_plan.sim.geometry import DrivableAreaChecker, object_size  # noqa: E402
from shield_plan.sim.traffic import AgentState  # noqa: E402

FIRST_SAMPLE_T = 10
LAST_SAMPLE_T = 109 - OUTPUT_STEPS


def logged_agents(scenario: Scenario, t: int) -> list[AgentState]:
    agents = []
    for tid, track in scenario.tracks.items():
        if track.is_ego or track.object_type not in COLLISION_OBJECT_TYPES:
            continue
        if t >= len(track.present) or not track.present[t]:
            continue
        length, width = object_size(track.object_type)
        agents.append(
            AgentState(
                track_id=tid,
                object_type=track.object_type,
                x=float(track.xy[t, 0]),
                y=float(track.xy[t, 1]),
                heading=float(track.heading[t]),
                vx=float(track.velocity[t, 0]),
                vy=float(track.velocity[t, 1]),
                length=length,
                width=width,
            )
        )
    return agents


def scenario_samples(scenario_dir: str, stride: int) -> tuple[np.ndarray, np.ndarray]:
    scenario = load_scenario(scenario_dir)
    route, _ = build_route(scenario)
    checker = DrivableAreaChecker(scenario.map)
    ego = scenario.ego
    h = ego.heading
    speed = ego.velocity[:, 0] * np.cos(h) + ego.velocity[:, 1] * np.sin(h)
    speed = np.where(np.isfinite(speed), np.maximum(speed, 0.0), 0.0)
    feats, targets = [], []
    prev_vel: dict[str, np.ndarray] = {}
    prev_agents = logged_agents(scenario, FIRST_SAMPLE_T - 1)
    prev_vel = {a.track_id: np.array([a.vx, a.vy]) for a in prev_agents}
    for t in range(FIRST_SAMPLE_T, LAST_SAMPLE_T + 1):
        agents = logged_agents(scenario, t)
        if (t - FIRST_SAMPLE_T) % stride == 0:
            history = EgoHistory(
                xy=ego.xy[max(0, t - 11) : t + 1],
                heading=ego.heading[max(0, t - 11) : t + 1],
                speed=speed[max(0, t - 11) : t + 1],
            )
            feats.append(build_features(history, route, agents, checker, prev_vel))
            future = ego.xy[t + 1 : t + 1 + OUTPUT_STEPS]
            targets.append(to_ego_frame(future, ego.xy[t], float(ego.heading[t])))
        prev_vel = {a.track_id: np.array([a.vx, a.vy]) for a in agents}
    if not feats:
        return np.zeros((0, FEATURE_DIM)), np.zeros((0, OUTPUT_STEPS, 2))
    return np.array(feats), np.array(targets)


def build_dataset(root: Path, stride: int, workers: int, limit: int | None):
    dirs = [str(p) for p in find_scenario_dirs(root)]
    if limit:
        dirs = dirs[:limit]
    xs, ys = [], []
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            results = pool.map(scenario_samples, dirs, [stride] * len(dirs), chunksize=8)
            for x, y in results:
                xs.append(x)
                ys.append(y)
    else:
        for d in dirs:
            x, y = scenario_samples(d, stride)
            xs.append(x)
            ys.append(y)
    return np.concatenate(xs), np.concatenate(ys), len(dirs)


def ade_fde(pred: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    err = np.linalg.norm(pred - target, axis=-1)
    return float(err.mean()), float(err[:, -1].mean())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--dev-dir", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=Path("checkpoints/policy.npz"))
    parser.add_argument("--cache-dir", type=Path, default=None, help="cache extracted features")
    parser.add_argument(
        "--stride", type=int, default=2, help="use every n-th timestep per scenario"
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--limit", type=int, default=None, help="use only the first n scenarios")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    import torch

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    def load_or_build(root: Path, name: str):
        cache = None if args.cache_dir is None else args.cache_dir / f"{name}_s{args.stride}.npz"
        if cache is not None and cache.is_file():
            data = np.load(cache)
            return data["x"], data["y"], int(data["n"])
        t = time.time()
        x, y, n = build_dataset(root, args.stride, args.workers, args.limit)
        print(f"{name}: {n} scenarios, {len(x)} samples, features in {time.time() - t:.1f} s")
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache, x=x, y=y, n=n)
        return x, y, n

    x_train, y_train, _ = load_or_build(args.train_dir, "train")
    if args.dev_dir is not None:
        x_dev, y_dev, _ = load_or_build(args.dev_dir, "dev")
    else:
        x_dev, y_dev = x_train[:0], y_train[:0]

    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0)
    std = np.where(std < 1e-3, 1.0, std)

    model = build_torch_model().to(device)
    model.set_normalization(mean, std)
    print(f"parameters: {parameter_count()}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps = max(1, args.epochs * int(np.ceil(len(x_train) / args.batch_size)))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps)

    xt = torch.as_tensor(x_train, dtype=torch.float32)
    yt = torch.as_tensor(y_train, dtype=torch.float32)
    best = float("inf")
    best_params = None
    history = []
    gen = torch.Generator().manual_seed(args.seed)
    for epoch in range(args.epochs):
        model.train()
        perm = torch.randperm(len(xt), generator=gen)
        total = 0.0
        t0 = time.time()
        for i in range(0, len(perm), args.batch_size):
            idx = perm[i : i + args.batch_size]
            xb = xt[idx].to(device)
            yb = yt[idx].to(device)
            pred = model(xb)
            loss = torch.nn.functional.smooth_l1_loss(pred, yb, beta=1.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            total += float(loss.detach()) * len(idx)
        row = {"epoch": epoch + 1, "train_loss": total / max(len(xt), 1)}
        params = model.export_numpy()
        if len(x_dev):
            pred = forward_numpy(params, x_dev)
            row["dev_ade"], row["dev_fde"] = ade_fde(pred, y_dev)
            score = row["dev_ade"]
        else:
            score = row["train_loss"]
        if score < best:
            best = score
            best_params = params
        row["seconds"] = time.time() - t0
        history.append(row)
        print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}))

    assert best_params is not None
    save_parameters(best_params, args.out)
    args.out.with_suffix(".history.json").write_text(json.dumps(history, indent=2))
    print(f"saved {args.out} (best score {best:.4f}, waypoint scale {WAYPOINT_SCALE})")


if __name__ == "__main__":
    main()
