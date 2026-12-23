"""Closed-loop benchmark helpers: planner registry, aggregation, bootstrap, and gates.

The metric definitions follow docs/protocol.md sections 4 and 6. Planners and the shield are
used as they are; the only variant defined here is the minimum-risk-only shield ablation,
which is a subclass used for evaluation and does not change the shield itself.
"""

from __future__ import annotations

import math
import os
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from shield_plan.planners.learned import LearnedPolicyPlanner
from shield_plan.planners.rule_based import RuleBasedPlanner
from shield_plan.shield.rollout import rollout_controls
from shield_plan.shield.safety_shield import SafetyShield, ShieldedPlanner
from shield_plan.sim.engine import (
    ConstantVelocityPlanner,
    LoggedAVReplayPlanner,
    Observation,
    PlanResult,
)
from shield_plan.sim.kinematics import MAX_ACCEL
from shield_plan.sim.metrics import (
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    bootstrap_ci,
    paired_bootstrap_difference,
)

TRAFFIC_MODES = ("log_replay", "reactive")
CORE_PLANNERS = ("constant_velocity", "rule_based", "pure_learned", "learned_plus_shield")
ABLATION_PLANNERS = (
    "shield_no_collision",
    "shield_no_drivable",
    "shield_no_kinematic",
    "shield_mrm_only",
)
SANITY_PLANNERS = ("log_replay_ego",)
ALL_PLANNERS = CORE_PLANNERS + ABLATION_PLANNERS + SANITY_PLANNERS

# G6 "the shield does not stop": the ego is stopped when its speed stays below this value for
# at least STOPPED_MIN_TICKS consecutive rollout ticks. The logged AV "keeps moving" when it
# never drops below the same speed during the rollout.
STOPPED_SPEED_M_S = 0.5
STOPPED_MIN_TICKS = 10


def limit_threads() -> None:
    """Pin numeric libraries to one thread (call before importing numpy in a fresh process)."""
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ.setdefault(name, "1")


class MinimumRiskOnlyShield(SafetyShield):
    """Shield ablation whose fallback is always a straight emergency brake.

    The proposal checks are unchanged. When the proposal is rejected, the fallback brakes at
    the maximum deceleration while holding the current steering angle, instead of searching
    the Frenet lattice. The rear-threat pull-away, which also relies on lattice candidates,
    is disabled.
    """

    def _fallback(self, observation: Observation, proposal: PlanResult, prop_roll, prediction):
        state = observation.ego
        horizon = self.config.horizon_steps
        roll = rollout_controls(
            state,
            np.full((1, horizon), -MAX_ACCEL),
            np.full((1, horizon), float(state.steering)),
        )
        traj = np.column_stack([roll.center[0, 1:], roll.heading[0, 1:], roll.speed[0, 1:]])
        result = PlanResult(
            trajectory=traj,
            control=(float(roll.accel_cmd[0, 0]), float(roll.steer_cmd[0, 0])),
            proposed_control=self._proposal_control(state, proposal),
            shielded=True,
            fallback_used=True,
        )
        return result, "mrm_emergency_brake", math.inf

    def _escape_from_rear(self, observation, proposal, prop_roll, prediction):
        return None


def make_planner(name: str, weights: str | Path | None):
    """Build a planner by registry name."""
    if name == "log_replay_ego":
        return LoggedAVReplayPlanner()
    if name == "constant_velocity":
        return ConstantVelocityPlanner()
    if name == "rule_based":
        return RuleBasedPlanner()
    if name == "pure_learned":
        return LearnedPolicyPlanner(weights)
    if name == "learned_plus_shield":
        return ShieldedPlanner(LearnedPolicyPlanner(weights))
    if name == "shield_no_collision":
        return ShieldedPlanner(
            LearnedPolicyPlanner(weights), SafetyShield(enable_collision_check=False)
        )
    if name == "shield_no_drivable":
        return ShieldedPlanner(
            LearnedPolicyPlanner(weights), SafetyShield(enable_offroad_check=False)
        )
    if name == "shield_no_kinematic":
        return ShieldedPlanner(
            LearnedPolicyPlanner(weights), SafetyShield(enable_kinematic_check=False)
        )
    if name == "shield_mrm_only":
        return ShieldedPlanner(LearnedPolicyPlanner(weights), MinimumRiskOnlyShield())
    raise ValueError("unknown planner: " + name)


def longest_run(mask: np.ndarray) -> int:
    best = run = 0
    for flag in np.asarray(mask, dtype=bool):
        run = run + 1 if flag else 0
        best = max(best, run)
    return best


def stopped(speeds: np.ndarray) -> bool:
    """Whether a speed series stays below the stop threshold for the minimum duration."""
    return longest_run(np.asarray(speeds) < STOPPED_SPEED_M_S) >= STOPPED_MIN_TICKS


def scenario_row(result, scenario, planner_name: str) -> dict:
    """Flatten one rollout into a per-scenario record."""
    m = result.metrics
    rec = result.record
    ego = scenario.ego
    h = ego.heading[49:110]
    logged_speed = ego.velocity[49:110, 0] * np.cos(h) + ego.velocity[49:110, 1] * np.sin(h)
    logged_speed = np.nan_to_num(np.maximum(logged_speed, 0.0))
    row = m.to_dict()
    row["planner"] = planner_name
    row["logged_keeps_moving"] = bool(np.all(logged_speed[1:] >= STOPPED_SPEED_M_S))
    row["ego_stopped"] = bool(stopped(rec.ego_speed[1:]))
    row["ego_min_speed"] = float(np.min(rec.ego_speed[1:]))
    row["logged_min_speed_rollout"] = float(np.min(logged_speed[1:]))
    if not math.isfinite(row["min_clearance_m"]):
        row["min_clearance_m"] = None
    for key in ("route_progress_raw", "route_progress_clipped"):
        if row[key] is not None and not math.isfinite(row[key]):
            row[key] = None
    return row


def _mean(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return float(np.mean(vals)) if vals else math.nan


def summarize(rows: list[dict]) -> dict:
    """Aggregate per-scenario rows of one planner and traffic mode."""
    n = len(rows)
    if n == 0:
        return {}
    moving = [r for r in rows if r["moving_reference"]]
    low = [r for r in rows if not r["moving_reference"]]
    eligible = [r for r in moving if r["logged_keeps_moving"]]
    collision = np.array([r["collision"] for r in rows], dtype=float)
    off_road = np.array([r["off_road"] for r in rows], dtype=float)
    return {
        "num_scenarios": n,
        "collision_rate": float(collision.mean()),
        "collision_rate_ci95": list(bootstrap_ci(collision)),
        "at_fault_collision_rate": _mean(r["at_fault_collision"] for r in rows),
        "passive_collision_rate": _mean(r["collision_passive"] for r in rows),
        "off_road_rate": float(off_road.mean()),
        "off_road_rate_ci95": list(bootstrap_ci(off_road)),
        "comfort_violation_rate": _mean(r["comfort_violation"] for r in rows),
        "num_moving_reference": len(moving),
        "progress_moving_mean": _mean(r["route_progress_clipped"] for r in moving),
        "progress_moving_raw_mean": _mean(r["route_progress_raw"] for r in moving),
        "num_low_displacement": len(low),
        "low_displacement_distance_mean_m": _mean(r["distance_travelled_m"] for r in low),
        "shield_intervention_tick_rate": _mean(r["shield_intervention_tick_rate"] for r in rows),
        "shield_intervention_scenario_rate": _mean(r["shield_intervened"] for r in rows),
        "fallback_tick_rate": _mean(r["fallback_tick_rate"] for r in rows),
        "num_moving_logged_keeps_moving": len(eligible),
        "ego_stopped_rate_logged_keeps_moving": _mean(r["ego_stopped"] for r in eligible),
    }


def align(rows_a: list[dict], rows_b: list[dict]) -> tuple[list[dict], list[dict]]:
    """Pair two row lists by scenario id, sorted by id."""
    a = {r["scenario_id"]: r for r in rows_a}
    b = {r["scenario_id"]: r for r in rows_b}
    ids = sorted(set(a) & set(b))
    if len(ids) != len(a) or len(ids) != len(b):
        raise ValueError("paired planners must cover the same scenarios")
    return [a[i] for i in ids], [b[i] for i in ids]


def paired_difference(values_a, values_b) -> dict:
    diff, lo, hi = paired_bootstrap_difference(
        np.asarray(values_a, dtype=float),
        np.asarray(values_b, dtype=float),
        n_resamples=BOOTSTRAP_RESAMPLES,
        seed=BOOTSTRAP_SEED,
    )
    return {
        "difference": diff,
        "ci95_low": lo,
        "ci95_high": hi,
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
    }


def compare(rows_a: list[dict], rows_b: list[dict]) -> dict:
    """Paired bootstrap comparison of planner A against planner B (A minus B)."""
    a, b = align(rows_a, rows_b)
    out = {
        "num_scenarios": len(a),
        "collision_rate": paired_difference(
            [r["collision"] for r in a], [r["collision"] for r in b]
        ),
        "at_fault_collision_rate": paired_difference(
            [r["at_fault_collision"] for r in a], [r["at_fault_collision"] for r in b]
        ),
        "off_road_rate": paired_difference([r["off_road"] for r in a], [r["off_road"] for r in b]),
        "comfort_violation_rate": paired_difference(
            [r["comfort_violation"] for r in a], [r["comfort_violation"] for r in b]
        ),
    }
    pairs = list(zip(a, b, strict=True))
    mov_a = [x for x, _ in pairs if x["moving_reference"]]
    mov_b = [y for x, y in pairs if x["moving_reference"]]
    out["progress_moving"] = paired_difference(
        [r["route_progress_clipped"] or 0.0 for r in mov_a],
        [r["route_progress_clipped"] or 0.0 for r in mov_b],
    )
    col_b = float(np.mean([r["collision"] for r in b])) if b else math.nan
    col_a = float(np.mean([r["collision"] for r in a])) if a else math.nan
    out["collision_relative_reduction"] = float((col_b - col_a) / col_b) if col_b > 0 else math.nan
    prog_b = _mean(r["route_progress_clipped"] for r in mov_b)
    prog_a = _mean(r["route_progress_clipped"] for r in mov_a)
    out["progress_moving_ratio"] = float(prog_a / prog_b) if prog_b > 0 else math.nan
    return out


def evaluate_gates(summary: dict, comparisons: dict, latency: dict | None) -> dict:
    """Evaluate gates G4-G7 on the headline (non-reactive) mode.

    summary and comparisons are keyed by planner for the log_replay mode.
    latency is the output of the section 4.6 latency benchmark, or None.
    """
    shield = summary["learned_plus_shield"]
    pure = summary["pure_learned"]
    vs_pure = comparisons["learned_plus_shield_vs_pure_learned"]
    gates: dict[str, dict] = {}

    rel = vs_pure["collision_relative_reduction"]
    col = vs_pure["collision_rate"]
    gates["G4"] = {
        "check": "collision reduction",
        "condition": "learned + shield reduces total collision rate vs pure learned by >= 50% "
        "relative, and the 95% bootstrap interval of the difference excludes zero",
        "collision_rate_pure_learned": pure["collision_rate"],
        "collision_rate_learned_plus_shield": shield["collision_rate"],
        "relative_reduction": rel,
        "difference": col["difference"],
        "difference_ci95": [col["ci95_low"], col["ci95_high"]],
        "passed": bool(rel >= 0.5 and col["excludes_zero"] and col["difference"] < 0),
    }

    off = vs_pure["off_road_rate"]
    gates["G5"] = {
        "check": "off-road reduction",
        "condition": "learned + shield off-road rate lower than pure learned, and the 95% "
        "bootstrap interval of the difference excludes zero",
        "off_road_rate_pure_learned": pure["off_road_rate"],
        "off_road_rate_learned_plus_shield": shield["off_road_rate"],
        "difference": off["difference"],
        "difference_ci95": [off["ci95_low"], off["ci95_high"]],
        "passed": bool(
            shield["off_road_rate"] < pure["off_road_rate"]
            and off["excludes_zero"]
            and off["difference"] < 0
        ),
    }

    ratio = vs_pure["progress_moving_ratio"]
    comfort_gap = shield["comfort_violation_rate"] - pure["comfort_violation_rate"]
    stop_rate = shield["ego_stopped_rate_logged_keeps_moving"]
    progress_ok = bool(ratio >= 0.9)
    comfort_ok = bool(comfort_gap <= 0.05 + 1e-12)
    stop_ok = bool(stop_rate <= 0.10 + 1e-12)
    gates["G6"] = {
        "check": "progress and comfort",
        "condition": "learned + shield moving-reference progress >= 90% of pure learned; comfort "
        "violation rate no more than 5 percentage points above pure learned; shield does not "
        "stop in more than 10% of moving-reference scenarios where the logged AV keeps moving",
        "progress_moving_pure_learned": pure["progress_moving_mean"],
        "progress_moving_learned_plus_shield": shield["progress_moving_mean"],
        "progress_ratio": ratio,
        "comfort_violation_pure_learned": pure["comfort_violation_rate"],
        "comfort_violation_learned_plus_shield": shield["comfort_violation_rate"],
        "comfort_gap_points": 100.0 * comfort_gap,
        "stop_definition": (
            "ego speed < 0.5 m/s for >= 10 consecutive ticks; logged AV keeps moving if its "
            "speed stays >= 0.5 m/s at every rollout timestep"
        ),
        "num_moving_logged_keeps_moving": shield["num_moving_logged_keeps_moving"],
        "ego_stopped_rate_logged_keeps_moving": stop_rate,
        "progress_passed": progress_ok,
        "comfort_passed": comfort_ok,
        "stop_passed": stop_ok,
        "passed": bool(progress_ok and comfort_ok and stop_ok),
    }

    if latency is None:
        gates["G7"] = {
            "check": "latency",
            "condition": "learned + shield p95 < 20.0 ms/tick on CPU under section 4.6",
            "passed": None,
            "note": "latency benchmark not provided",
        }
    else:
        p95 = latency["planners"]["learned_plus_shield"]["p95_ms"]
        gates["G7"] = {
            "check": "latency",
            "condition": "learned + shield p95 < 20.0 ms/tick on CPU under section 4.6",
            "p95_ms": p95,
            "passed": bool(p95 < 20.0),
        }
    return gates


def group_rows(rows: list[dict]) -> dict[tuple[str, str], list[dict]]:
    groups: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        groups.setdefault((row["traffic_mode"], row["planner"]), []).append(row)
    return groups
