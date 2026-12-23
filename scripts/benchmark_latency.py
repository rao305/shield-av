#!/usr/bin/env python
"""Single-process CPU latency benchmark from docs/protocol.md section 4.6.

Runs in one process with the numeric library thread counts fixed to 1. For every scenario,
each planner gets 20 warm-up ticks (excluded) and is then timed over all 60 closed-loop
rollout ticks with time.perf_counter. The timed call is the planner call; for planners that
return a trajectory, the simulator tracker converts it to a control afterwards, and that
conversion is reported separately.

Example:
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python scripts/benchmark_latency.py \
        --split-dir data/av2/test --weights results/cp2/policy_weights.npz \
        --out results/cp3/latency_single_process.json
"""

from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_benchmark import select_scenarios  # noqa: E402

from shield_plan.data.av2 import load_scenario  # noqa: E402
from shield_plan.evaluation.benchmark import make_planner  # noqa: E402
from shield_plan.sim.engine import (  # noqa: E402
    ROLLOUT_START,
    ROLLOUT_STEPS,
    ClosedLoopSimulator,
    Observation,
)
from shield_plan.sim.kinematics import TrajectoryTracker, initial_state_from_log  # noqa: E402
from shield_plan.sim.traffic import TrafficSimulator  # noqa: E402

DEFAULT_PLANNERS = ("constant_velocity", "rule_based", "pure_learned", "learned_plus_shield")
WARMUP_TICKS = 20


def cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def timed_rollout(sim: ClosedLoopSimulator, scenario, planner) -> tuple[np.ndarray, np.ndarray]:
    """Closed-loop rollout that times each planner call and each tracker conversion."""
    planner.reset(scenario)
    state = initial_state_from_log(scenario.ego.xy, scenario.ego.heading, scenario.ego.velocity)
    traffic = TrafficSimulator(scenario, sim.traffic_mode, ROLLOUT_START)
    tracker = TrajectoryTracker()

    obs0 = Observation(
        scenario,
        1,
        ROLLOUT_START,
        state,
        np.array(state.center),
        traffic.agents_at(ROLLOUT_START),
        sim.traffic_mode,
    )
    for _ in range(WARMUP_TICKS):
        planner.plan(obs0)
    planner.reset(scenario)

    plan_ms = np.zeros(ROLLOUT_STEPS)
    track_ms = np.zeros(ROLLOUT_STEPS)
    for k in range(1, ROLLOUT_STEPS + 1):
        t_now = ROLLOUT_START + k - 1
        obs = Observation(
            scenario,
            k,
            t_now,
            state,
            np.array(state.center),
            traffic.agents_at(t_now),
            sim.traffic_mode,
        )
        t0 = time.perf_counter()
        result = planner.plan(obs)
        t1 = time.perf_counter()
        plan_ms[k - 1] = (t1 - t0) * 1000.0
        if result.control is not None:
            accel, steer = result.control
        else:
            t2 = time.perf_counter()
            accel, steer = tracker.control(state, result.trajectory, 0)
            track_ms[k - 1] = (time.perf_counter() - t2) * 1000.0
        from shield_plan.sim.kinematics import step

        state, _ = step(state, float(accel), float(steer))
        traffic.advance(np.array(state.center), state.speed, state.heading)
    return plan_ms, track_ms


def percentiles(values: np.ndarray) -> dict:
    return {
        "num_ticks": int(values.size),
        "mean_ms": float(values.mean()),
        "p50_ms": float(np.percentile(values, 50)),
        "p90_ms": float(np.percentile(values, 90)),
        "p95_ms": float(np.percentile(values, 95)),
        "p99_ms": float(np.percentile(values, 99)),
        "max_ms": float(values.max()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--ids-file", type=Path, default=None)
    parser.add_argument("--weights", type=Path, default=ROOT / "results/cp2/policy_weights.npz")
    parser.add_argument("--planners", nargs="+", default=list(DEFAULT_PLANNERS))
    parser.add_argument("--modes", nargs="+", default=["log_replay", "reactive"])
    parser.add_argument("--limit", type=int, default=None, help="use the first N scenarios only")
    parser.add_argument(
        "--out", type=Path, default=ROOT / "results/cp3/latency_single_process.json"
    )
    args = parser.parse_args()

    dirs = select_scenarios(args.split_dir, args.ids_file, args.limit)
    out: dict = {
        "protocol": "docs/protocol.md section 4.6",
        "split": args.split_dir.name,
        "num_scenarios": len(dirs),
        "warmup_ticks_per_scenario": WARMUP_TICKS,
        "timed_ticks_per_scenario": ROLLOUT_STEPS,
        "single_process": True,
        "thread_env": {
            n: os.environ.get(n)
            for n in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
        },
        "cpu_model": cpu_model(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "weights": str(args.weights),
        "timing_note": "plan_ms times planner.plan, as the rollout engine does; "
        "plan_plus_tracker_ms adds the simulator tracker conversion for planners that return "
        "a trajectory (constant velocity, rule-based)",
        "modes": {},
    }
    t_start = time.time()
    for mode in args.modes:
        sim = ClosedLoopSimulator(traffic_mode=mode)
        per_planner = {p: ([], []) for p in args.planners}
        for d in dirs:
            scenario = load_scenario(d)
            for name in args.planners:
                plan_ms, track_ms = timed_rollout(sim, scenario, make_planner(name, args.weights))
                per_planner[name][0].append(plan_ms)
                per_planner[name][1].append(track_ms)
        mode_out = {}
        for name, (plans, tracks) in per_planner.items():
            plan = np.concatenate(plans)
            total = plan + np.concatenate(tracks)
            mode_out[name] = percentiles(plan)
            mode_out[name]["plan_plus_tracker"] = percentiles(total)
        out["modes"][mode] = mode_out
        print(mode)
        for name, s in mode_out.items():
            print(
                "  ",
                name.ljust(22),
                " ".join(
                    k.split("_")[0] + "=" + f"{s[k]:.3f}"
                    for k in ("p50_ms", "p90_ms", "p95_ms", "p99_ms", "max_ms")
                ),
            )
    # Headline latency uses the non-reactive mode, consistent with the headline comparison.
    out["planners"] = out["modes"][args.modes[0]]
    out["headline_mode"] = args.modes[0]
    p95 = out["planners"].get("learned_plus_shield", {}).get("p95_ms")
    out["gate_g7"] = {
        "condition": "learned + shield p95 < 20.0 ms/tick",
        "p95_ms": p95,
        "passed": None if p95 is None else bool(p95 < 20.0),
    }
    out["wall_seconds"] = time.time() - t_start
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    print("G7", out["gate_g7"], "wall", round(out["wall_seconds"], 1))


if __name__ == "__main__":
    main()
