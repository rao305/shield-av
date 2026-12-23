#!/usr/bin/env python
"""Run closed-loop benchmarks of the planners and safety shield ablations on a scenario split.

Each scenario is rolled out with every requested planner in every requested traffic mode.
Per-scenario metrics are written as JSON lines, and an aggregate summary with paired
bootstrap 95% intervals (1,000 resamples, seed 2026) and the protocol gates G4-G6 is written
as JSON. Gates use the non-reactive (log replay) traffic mode, as docs/protocol.md specifies.

Example:
    python scripts/run_benchmark.py --split-dir data/av2/test --weights results/cp2/policy_weights.npz \
        --modes log_replay reactive --planners core ablations --workers 8 --out-dir results/cp3
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shield_plan.data.av2 import find_scenario_dirs, load_scenario  # noqa: E402
from shield_plan.evaluation.benchmark import (  # noqa: E402
    ABLATION_PLANNERS,
    ALL_PLANNERS,
    CORE_PLANNERS,
    TRAFFIC_MODES,
    compare,
    evaluate_gates,
    group_rows,
    make_planner,
    scenario_row,
    summarize,
)
from shield_plan.sim.engine import ClosedLoopSimulator  # noqa: E402

COMPARISONS = (
    ("learned_plus_shield", "pure_learned"),
    ("learned_plus_shield", "rule_based"),
    ("learned_plus_shield", "constant_velocity"),
    ("rule_based", "pure_learned"),
    ("shield_no_collision", "learned_plus_shield"),
    ("shield_no_drivable", "learned_plus_shield"),
    ("shield_no_kinematic", "learned_plus_shield"),
    ("shield_mrm_only", "learned_plus_shield"),
)

_WEIGHTS: str | None = None
_PLANNERS: tuple[str, ...] = ()
_MODES: tuple[str, ...] = ()


def expand_planners(names: list[str]) -> list[str]:
    out: list[str] = []
    for name in names:
        if name == "core":
            group = CORE_PLANNERS
        elif name == "ablations":
            group = ABLATION_PLANNERS
        elif name == "all":
            group = ALL_PLANNERS
        elif name in ALL_PLANNERS:
            group = (name,)
        else:
            raise SystemExit("unknown planner: " + name)
        out.extend(p for p in group if p not in out)
    return out


def select_scenarios(split_dir: Path, ids_file: Path | None, limit: int | None) -> list[Path]:
    dirs = find_scenario_dirs(split_dir)
    if ids_file is not None:
        ids = ids_file.read_text().split()
        by_id = {p.name: p for p in dirs}
        missing = [i for i in ids if i not in by_id]
        if missing:
            raise SystemExit(
                str(len(missing)) + " scenario ids are missing under " + str(split_dir)
            )
        dirs = [by_id[i] for i in sorted(ids)]
    if limit is not None:
        dirs = dirs[:limit]
    return dirs


def _init(weights: str | None, planners: tuple[str, ...], modes: tuple[str, ...]) -> None:
    global _WEIGHTS, _PLANNERS, _MODES
    _WEIGHTS, _PLANNERS, _MODES = weights, planners, modes


def run_scenario(path: str) -> list[dict]:
    scenario = load_scenario(path)
    rows = []
    for mode in _MODES:
        sim = ClosedLoopSimulator(traffic_mode=mode)
        for name in _PLANNERS:
            result = sim.rollout(scenario, make_planner(name, _WEIGHTS))
            rows.append(scenario_row(result, scenario, name))
    return rows


def git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except Exception:  # noqa: BLE001
        return None


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_summary(rows: list[dict], planners: list[str], modes: list[str], latency) -> dict:
    groups = group_rows(rows)
    results: dict[str, dict] = {}
    comparisons: dict[str, dict] = {}
    for mode in modes:
        results[mode] = {p: summarize(groups[(mode, p)]) for p in planners if (mode, p) in groups}
        comparisons[mode] = {}
        for a, b in COMPARISONS:
            if (mode, a) in groups and (mode, b) in groups:
                comparisons[mode][a + "_vs_" + b] = compare(groups[(mode, a)], groups[(mode, b)])
    gates = None
    head = results.get("log_replay", {})
    if "learned_plus_shield" in head and "pure_learned" in head:
        gates = evaluate_gates(head, comparisons["log_replay"], latency)
    return {"results": results, "comparisons": comparisons, "gates": gates}


def format_table(summary: dict) -> str:
    cols = [
        ("collision_rate", "coll"),
        ("at_fault_collision_rate", "at_fault"),
        ("off_road_rate", "offroad"),
        ("progress_moving_mean", "progress"),
        ("comfort_violation_rate", "comfort"),
        ("shield_intervention_scenario_rate", "int_scen"),
        ("shield_intervention_tick_rate", "int_tick"),
        ("fallback_tick_rate", "fallback"),
    ]
    lines = []
    for mode, per in summary["results"].items():
        lines.append(mode)
        lines.append("  " + "planner".ljust(22) + "".join(c[1].rjust(10) for c in cols))
        for name, s in per.items():
            cells = "".join((f"{100 * s[k]:.1f}").rjust(10) for k, _ in cols)
            lines.append("  " + name.ljust(22) + cells)
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--ids-file", type=Path, default=None, help="optional scenario id list")
    parser.add_argument("--weights", type=Path, default=ROOT / "results/cp2/policy_weights.npz")
    parser.add_argument("--modes", nargs="+", default=list(TRAFFIC_MODES), choices=TRAFFIC_MODES)
    parser.add_argument(
        "--planners",
        nargs="+",
        default=["core", "ablations"],
        help="planner names, or the groups core, ablations, all",
    )
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results/cp3")
    parser.add_argument("--tag", default=None, help="output file suffix (default: split dir name)")
    parser.add_argument("--latency", type=Path, default=None, help="latency JSON for gate G7")
    parser.add_argument(
        "--from-rows",
        type=Path,
        default=None,
        help="recompute the summary from an existing per-scenario JSONL instead of simulating",
    )
    args = parser.parse_args()

    planners = expand_planners(args.planners)
    modes = list(args.modes)
    tag = args.tag or args.split_dir.name
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows_path = args.out_dir / ("per_scenario_" + tag + ".jsonl")
    summary_path = args.out_dir / ("benchmark_" + tag + ".json")

    t0 = time.time()
    if args.from_rows is not None:
        rows = [json.loads(line) for line in args.from_rows.read_text().splitlines() if line]
        scenario_ids = sorted({r["scenario_id"] for r in rows})
        planners = [p for p in ALL_PLANNERS if any(r["planner"] == p for r in rows)]
        modes = [m for m in TRAFFIC_MODES if any(r["traffic_mode"] == m for r in rows)]
    else:
        dirs = select_scenarios(args.split_dir, args.ids_file, args.limit)
        scenario_ids = [p.name for p in dirs]
        init_args = (str(args.weights), tuple(planners), tuple(modes))
        rows = []
        if args.workers <= 1:
            _init(*init_args)
            for d in dirs:
                rows.extend(run_scenario(str(d)))
        else:
            with ProcessPoolExecutor(args.workers, initializer=_init, initargs=init_args) as pool:
                for part in pool.map(run_scenario, [str(d) for d in dirs], chunksize=2):
                    rows.extend(part)
        with open(rows_path, "w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
    wall = time.time() - t0

    latency = json.loads(args.latency.read_text()) if args.latency else None
    summary = build_summary(rows, planners, modes, latency)
    summary = {
        "split": args.split_dir.name,
        "split_dir": str(args.split_dir),
        "num_scenarios": len(scenario_ids),
        "scenario_ids_sha256": hashlib.sha256("\n".join(sorted(scenario_ids)).encode()).hexdigest(),
        "weights": str(args.weights),
        "weights_sha256": sha256_file(args.weights) if args.weights.is_file() else None,
        "git_commit": git_commit(),
        "planners": planners,
        "modes": modes,
        "workers": args.workers,
        "wall_seconds": wall,
        "bootstrap": {"resamples": 1000, "seed": 2026, "method": "paired percentile bootstrap"},
        "headline_mode": "log_replay",
        **summary,
    }
    summary_path.write_text(json.dumps(summary, indent=1) + "\n")
    print(format_table(summary))
    if summary["gates"]:
        for gate, g in summary["gates"].items():
            print(gate, "PASS" if g["passed"] else ("n/a" if g["passed"] is None else "FAIL"))
    print("scenarios", len(scenario_ids), "wall", round(wall, 1), "s")
    print("wrote", summary_path)


if __name__ == "__main__":
    main()
