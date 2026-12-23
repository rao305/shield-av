from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from conftest import write_synthetic_scenario
from shield_plan.data.av2 import load_scenario
from shield_plan.evaluation import benchmark as B
from shield_plan.evaluation.replay import build_replay
from shield_plan.shield.safety_shield import SafetyShield, ShieldedPlanner

ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _row(sid: str, planner: str, mode: str = "log_replay", **overrides) -> dict:
    row = {
        "scenario_id": sid,
        "planner": planner,
        "traffic_mode": mode,
        "collision": False,
        "at_fault_collision": False,
        "collision_passive": False,
        "off_road": False,
        "moving_reference": True,
        "route_progress_clipped": 0.9,
        "route_progress_raw": 0.9,
        "distance_travelled_m": 10.0,
        "comfort_violation": False,
        "shield_intervention_tick_rate": 0.0,
        "shield_intervened": False,
        "fallback_tick_rate": 0.0,
        "logged_keeps_moving": True,
        "ego_stopped": False,
    }
    row.update(overrides)
    return row


def test_planner_registry_builds_every_planner(tmp_path):
    for name in B.ALL_PLANNERS:
        planner = B.make_planner(name, None)
        assert hasattr(planner, "plan")
    with pytest.raises(ValueError):
        B.make_planner("does_not_exist", None)


def test_ablation_configs():
    no_col = B.make_planner("shield_no_collision", None)
    no_off = B.make_planner("shield_no_drivable", None)
    no_kin = B.make_planner("shield_no_kinematic", None)
    mrm = B.make_planner("shield_mrm_only", None)
    assert isinstance(no_col, ShieldedPlanner)
    assert no_col.shield.config.enable_collision_check is False
    assert no_off.shield.config.enable_offroad_check is False
    assert no_kin.shield.config.enable_kinematic_check is False
    assert isinstance(mrm.shield, B.MinimumRiskOnlyShield)
    assert mrm.shield.config.enable_collision_check is True
    full = B.make_planner("learned_plus_shield", None)
    assert isinstance(full.shield, SafetyShield)
    assert full.shield.config.enable_collision_check is True


def test_stopped_requires_consecutive_ticks():
    speeds = np.ones(60) * 5.0
    speeds[10:19] = 0.0  # nine ticks is not enough
    assert not B.stopped(speeds)
    speeds[10:20] = 0.0
    assert B.stopped(speeds)
    split = np.ones(60) * 5.0
    split[0:6] = 0.0
    split[20:26] = 0.0
    assert not B.stopped(split)


def test_summarize_rates_and_progress():
    rows = [
        _row("a", "p", collision=True, at_fault_collision=True, route_progress_clipped=0.8),
        _row("b", "p", collision=True, collision_passive=True, off_road=True),
        _row(
            "c", "p", moving_reference=False, route_progress_clipped=None, distance_travelled_m=2.0
        ),
        _row("d", "p", comfort_violation=True, route_progress_clipped=1.0),
    ]
    s = B.summarize(rows)
    assert s["num_scenarios"] == 4
    assert s["collision_rate"] == pytest.approx(0.5)
    assert s["at_fault_collision_rate"] == pytest.approx(0.25)
    assert s["passive_collision_rate"] == pytest.approx(0.25)
    assert s["off_road_rate"] == pytest.approx(0.25)
    assert s["comfort_violation_rate"] == pytest.approx(0.25)
    assert s["num_moving_reference"] == 3
    assert s["progress_moving_mean"] == pytest.approx((0.8 + 0.9 + 1.0) / 3)
    assert s["low_displacement_distance_mean_m"] == pytest.approx(2.0)
    lo, hi = s["collision_rate_ci95"]
    assert lo <= 0.5 <= hi


def test_paired_bootstrap_is_deterministic_and_pairs_by_id():
    a = [_row(str(i), "a", collision=(i % 10 == 0)) for i in range(100)]
    b = [_row(str(i), "b", collision=(i % 2 == 0)) for i in range(100)]
    first = B.compare(a, list(reversed(b)))
    second = B.compare(a, b)
    assert first == second
    col = first["collision_rate"]
    assert col["difference"] == pytest.approx(0.1 - 0.5)
    assert col["ci95_low"] <= col["difference"] <= col["ci95_high"]
    assert col["excludes_zero"]
    assert first["collision_relative_reduction"] == pytest.approx(0.8)
    with pytest.raises(ValueError):
        B.compare(a, b[:-1])


def test_paired_difference_identical_inputs():
    x = [0, 1, 0, 1, 1]
    d = B.paired_difference(x, x)
    assert d["difference"] == 0.0
    assert not d["excludes_zero"]


def _gate_inputs(shield_collision: float, comfort_shield: float = 0.2, stopped: float = 0.0):
    n = 200
    pure, shield = [], []
    for i in range(n):
        pure.append(
            _row(
                str(i),
                "pure_learned",
                collision=i < 50,
                off_road=i >= 180,
                comfort_violation=i < 40,
            )
        )
        shield.append(
            _row(
                str(i),
                "learned_plus_shield",
                collision=i < round(shield_collision * n),
                comfort_violation=i < round(comfort_shield * n),
                ego_stopped=i < round(stopped * n),
            )
        )
    summary = {"pure_learned": B.summarize(pure), "learned_plus_shield": B.summarize(shield)}
    comparisons = {"learned_plus_shield_vs_pure_learned": B.compare(shield, pure)}
    return summary, comparisons


def test_gates_pass_when_shield_improves_safety():
    summary, comparisons = _gate_inputs(0.10)
    latency = {"planners": {"learned_plus_shield": {"p95_ms": 7.0}}}
    gates = B.evaluate_gates(summary, comparisons, latency)
    assert gates["G4"]["passed"]
    assert gates["G4"]["relative_reduction"] == pytest.approx(0.6)
    assert gates["G5"]["passed"]
    assert gates["G6"]["passed"]
    assert gates["G7"]["passed"]


def test_gates_fail_on_small_reduction_comfort_stops_and_latency():
    summary, comparisons = _gate_inputs(0.20, comfort_shield=0.30, stopped=0.15)
    latency = {"planners": {"learned_plus_shield": {"p95_ms": 25.0}}}
    gates = B.evaluate_gates(summary, comparisons, latency)
    assert not gates["G4"]["passed"]  # only 20% relative reduction
    assert not gates["G6"]["comfort_passed"]
    assert not gates["G6"]["stop_passed"]
    assert not gates["G6"]["passed"]
    assert not gates["G7"]["passed"]
    assert B.evaluate_gates(summary, comparisons, None)["G7"]["passed"] is None


def test_benchmark_script_groups_and_selection(tmp_path):
    rb = _load_script("run_benchmark")
    assert rb.expand_planners(["core", "ablations"]) == list(B.CORE_PLANNERS + B.ABLATION_PLANNERS)
    assert rb.expand_planners(["rule_based", "core"])[0] == "rule_based"
    with pytest.raises(SystemExit):
        rb.expand_planners(["nope"])
    for sid in ("s2", "s1", "s3"):
        write_synthetic_scenario(tmp_path, scenario_id=sid)
    ids = tmp_path / "ids.txt"
    ids.write_text("s3\ns1\n")
    chosen = rb.select_scenarios(tmp_path, ids, None)
    assert [p.name for p in chosen] == ["s1", "s3"]
    assert len(rb.select_scenarios(tmp_path, None, 2)) == 2


def test_benchmark_runs_on_synthetic_scenario(tmp_path):
    rb = _load_script("run_benchmark")
    sdir = write_synthetic_scenario(tmp_path)
    rb._init(None, ("pure_learned", "learned_plus_shield", "shield_mrm_only"), ("log_replay",))
    rows = rb.run_scenario(str(sdir))
    assert [r["planner"] for r in rows] == [
        "pure_learned",
        "learned_plus_shield",
        "shield_mrm_only",
    ]
    summary = rb.build_summary(
        rows, ["pure_learned", "learned_plus_shield", "shield_mrm_only"], ["log_replay"], None
    )
    assert summary["results"]["log_replay"]["pure_learned"]["num_scenarios"] == 1
    assert "learned_plus_shield_vs_pure_learned" in summary["comparisons"]["log_replay"]
    assert set(summary["gates"]) == {"G4", "G5", "G6", "G7"}
    json.dumps(summary)


def test_latency_percentiles():
    lat = _load_script("benchmark_latency")
    p = lat.percentiles(np.arange(1, 101, dtype=float))
    assert p["num_ticks"] == 100
    assert p["p50_ms"] == pytest.approx(50.5)
    assert p["max_ms"] == 100.0
    assert lat.cpu_model()


def test_replay_export_contains_viewer_layers(tmp_path):
    sdir = write_synthetic_scenario(tmp_path)
    scenario = load_scenario(sdir)
    replay = build_replay(scenario, "log_replay", None, meta={"category": "test"})
    assert replay["selection"]["category"] == "test"
    assert replay["map"]["drivable_areas"]
    assert replay["map"]["lane_centerlines"]
    assert len(replay["logged_av"]["x"]) == 110
    assert set(replay["planners"]) == {
        "pure_learned",
        "learned_plus_shield",
        "rule_based",
        "log_replay_ego",
    }
    shield = replay["planners"]["learned_plus_shield"]
    assert len(shield["ego"]["x"]) == 61
    assert len(shield["ego"]["boxes"]) == 61
    assert len(shield["ego"]["boxes"][0]) == 4
    assert len(shield["agents"]) == 61
    assert len(shield["series"]["clearance_m"]) == 60
    assert len(shield["series"]["speed_m_s"]) == 61
    assert len(shield["shield"]["reason"]) == 60
    assert len(shield["shield"]["fallback_mode"]) == 60
    assert "shield" not in replay["planners"]["pure_learned"]
    json.dumps(replay)
