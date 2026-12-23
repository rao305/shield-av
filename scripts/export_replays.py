#!/usr/bin/env python
"""Export curated closed-loop replay traces from a benchmark run for the 2D viewer.

Reads the per-scenario JSON lines written by scripts/run_benchmark.py and picks eight
held-out scenarios with fixed, deterministic rules:

1-3. pure learned collides and learned + shield avoids it, in non-reactive mode: a lead
     vehicle collision, a collision with a crossing or cutting-in agent, and a collision
     with an agent approaching from behind or the side
4-5. pure learned leaves the drivable area and learned + shield stays inside
6.   learned + shield completes the route with high progress and no intervention
7.   the outcome differs between non-reactive and reactive traffic
8.   a failure case where learned + shield still collides

Each trace holds the map layers, the logged AV, and the rollouts of pure learned,
learned + shield, rule-based, and the logged-AV replay, with per-tick shield reasons.

Example:
    python scripts/export_replays.py --split-dir data/av2/test \
        --per-scenario results/cp3/per_scenario_test_2000.jsonl --out-dir results/cp3/replays
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shield_plan.data.av2 import load_scenario  # noqa: E402
from shield_plan.data.schema import Scenario  # noqa: E402
from shield_plan.evaluation.benchmark import make_planner  # noqa: E402
from shield_plan.evaluation.replay import build_replay  # noqa: E402
from shield_plan.sim.engine import ROLLOUT_START, ClosedLoopSimulator  # noqa: E402
from shield_plan.sim.geometry import (  # noqa: E402
    EGO_LENGTH,
    EGO_WIDTH,
    box_corners,
    signed_box_distance,
)


def load_rows(path: Path) -> dict[tuple[str, str, str], dict]:
    rows = {}
    for line in path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            rows[(r["traffic_mode"], r["planner"], r["scenario_id"])] = r
    return rows


def collision_partner(scenario: Scenario, planner: str, weights, row: dict):
    """Agent whose box overlaps the simulated ego box at the first collision step.

    Returns ``(object_type, lon, lat, relative_heading_deg)`` in the ego frame, or None.
    """
    step = row["collision_step"]
    if step is None:
        return None
    sim = ClosedLoopSimulator(traffic_mode=row["traffic_mode"])
    rec = sim.rollout(scenario, make_planner(planner, weights)).record
    k = step - ROLLOUT_START - 1
    ec = rec.ego_center[k + 1]
    eh = float(rec.ego_heading[k + 1])
    ego = box_corners(ec.reshape(1, 2), [eh], [EGO_LENGTH], [EGO_WIDTH])
    fwd = np.array([np.cos(eh), np.sin(eh)])
    left = np.array([-fwd[1], fwd[0]])
    for a in rec.agents[k]:
        other = box_corners(np.array([[a.x, a.y]]), [a.heading], [a.length], [a.width])
        overlap, _ = signed_box_distance(ego, [eh], other, [a.heading])
        if overlap[0]:
            rel = np.array([a.x, a.y]) - ec
            rh = abs(np.degrees(np.arctan2(np.sin(a.heading - eh), np.cos(a.heading - eh))))
            return a.object_type, float(rel @ fwd), float(rel @ left), float(rh)
    return None


def classify_collision(partner, passive: bool) -> str:
    """Label a collision as lead, crossing, side, passive_rear, or other."""
    if partner is None:
        return "unknown"
    _, lon, lat, rel_heading = partner
    if passive:
        return "passive_rear"
    if lon > 0 and abs(lat) < 1.8 and rel_heading < 30:
        return "lead"
    if rel_heading > 45:
        return "crossing"
    if abs(lat) >= 1.5:
        return "side"
    return "other"


def select(rows: dict, split_dir: Path, weights) -> list[dict]:
    ids = sorted({k[2] for k in rows})

    def get(mode, planner, sid):
        return rows.get((mode, planner, sid))

    picks: list[dict] = []
    used: set[str] = set()

    def add(sid, mode, category, note, **extra):
        picks.append(
            {"scenario_id": sid, "traffic_mode": mode, "category": category, "note": note, **extra}
        )
        used.add(sid)

    # 1-3: collisions avoided by the shield, grouped by the geometry of the collision.
    by_type: dict[str, list[str]] = {}
    for sid in ids:
        pl = get("log_replay", "pure_learned", sid)
        sh = get("log_replay", "learned_plus_shield", sid)
        if not (pl and sh and pl["collision"] and not sh["collision"] and not sh["off_road"]):
            continue
        logged = get("log_replay", "log_replay_ego", sid)
        # Skip scenes where the logged AV itself is hard to read in a replay, or where the
        # shield ends with little progress, so the side-by-side comparison stays legible.
        if pl["off_road"] or (sh["route_progress_clipped"] or 0.0) < 0.7:
            continue
        if logged is not None and (
            logged["collision"] or not 0.8 <= (logged["route_progress_clipped"] or 0.0) <= 1.2
        ):
            continue
        scenario = load_scenario(split_dir / sid)
        partner = collision_partner(scenario, "pure_learned", weights, pl)
        by_type.setdefault(classify_collision(partner, pl["collision_passive"]), []).append(sid)
    wanted = [
        ("lead", "pure learned hits a lead vehicle ahead; learned + shield avoids"),
        ("crossing", "pure learned hits a crossing vehicle; learned + shield avoids"),
        ("side", "pure learned hits a vehicle alongside it (merge or cut-in); shield avoids"),
    ]
    for kind, note in wanted:
        for sid in by_type.get(kind, []):
            if sid not in used:
                add(sid, "log_replay", "collision_avoided_" + kind, note)
                break

    # 4-5: off-road avoided.
    count = 0
    for sid in ids:
        pl = get("log_replay", "pure_learned", sid)
        sh = get("log_replay", "learned_plus_shield", sid)
        if sid in used or not (pl and sh):
            continue
        if pl["off_road"] and not sh["off_road"] and not sh["collision"] and not pl["collision"]:
            add(
                sid,
                "log_replay",
                "off_road_avoided",
                "pure learned leaves the drivable area; learned + shield stays inside",
            )
            count += 1
            if count == 2:
                break

    # 6: safe pass-through with high progress and no intervention.
    best = None
    for sid in ids:
        sh = get("log_replay", "learned_plus_shield", sid)
        if sid in used or not sh or not sh["moving_reference"]:
            continue
        if sh["collision"] or sh["off_road"] or sh["shield_intervened"] or sh["comfort_violation"]:
            continue
        score = sh["route_progress_clipped"] or 0.0
        if best is None or score > best[0]:
            best = (score, sid)
    if best:
        add(
            best[1],
            "log_replay",
            "safe_high_progress",
            "learned + shield follows the route with no shield intervention",
        )

    # 7: reactive versus non-reactive difference, preferring a case where the ego keeps moving.
    candidates = []
    for sid in ids:
        a = get("log_replay", "learned_plus_shield", sid)
        b = get("reactive", "learned_plus_shield", sid)
        if sid in used or not (a and b) or a["collision"] == b["collision"]:
            continue
        moving = b["distance_travelled_m"] >= 10.0 and not b["off_road"]
        candidates.append((not moving, sid))
    if candidates:
        _, sid = min(candidates)
        add(
            sid,
            "log_replay",
            "reactive_vs_log_replay",
            "learned + shield outcome differs between log-replay and reactive traffic",
            include_other_mode=True,
        )

    # 8: failure case, prefer a passive rear-end collision of the shield.
    failures = [
        sid
        for sid in ids
        if sid not in used
        and get("log_replay", "learned_plus_shield", sid)
        and get("log_replay", "learned_plus_shield", sid)["collision"]
    ]
    passive = [
        s for s in failures if get("log_replay", "learned_plus_shield", s)["collision_passive"]
    ]
    moving = [
        s
        for s in (passive or failures)
        if get("log_replay", "learned_plus_shield", s)["distance_travelled_m"] >= 10.0
    ]
    chosen = moving or passive or failures
    if chosen:
        sid = chosen[0]
        kind = "passive rear-end collision" if sid in passive else "collision"
        add(sid, "log_replay", "shield_failure", "learned + shield still has a " + kind)
    return picks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--per-scenario", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=ROOT / "results/cp2/policy_weights.npz")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results/cp3/replays")
    parser.add_argument(
        "--selection",
        type=Path,
        default=None,
        help="optional JSON list of picks that overrides the automatic selection",
    )
    args = parser.parse_args()

    rows = load_rows(args.per_scenario)
    picks = (
        json.loads(args.selection.read_text())
        if args.selection
        else select(rows, args.split_dir, args.weights)
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for i, pick in enumerate(picks, start=1):
        sid = pick["scenario_id"]
        scenario = load_scenario(args.split_dir / sid)
        replay = build_replay(scenario, pick["traffic_mode"], args.weights, meta=pick)
        name = "{:02d}_{}_{}.json".format(i, pick["category"], sid[:8])
        (args.out_dir / name).write_text(json.dumps(replay, separators=(",", ":")) + "\n")
        entry = {"file": name, **pick, "outcomes": {}}
        for pname, trace in replay["planners"].items():
            m = trace["metrics"]
            entry["outcomes"][pname] = {
                "collision": m["collision"],
                "collision_passive": m["collision_passive"],
                "off_road": m["off_road"],
                "route_progress_clipped": m["route_progress_clipped"],
                "shield_intervened": m["shield_intervened"],
            }
        manifest.append(entry)
        print(name, pick["note"])
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print("wrote", len(manifest), "replays to", args.out_dir)


if __name__ == "__main__":
    main()
