from __future__ import annotations

import math

import numpy as np
import pytest

from conftest import REAL_SAMPLE
from shield_plan.data import find_scenario_dirs, load_scenario
from shield_plan.sim.geometry import DrivableAreaChecker
from shield_plan.sim.metrics import (
    RolloutRecord,
    aggregate_metrics,
    bootstrap_ci,
    compute_scenario_metrics,
    dynamics_series,
    paired_bootstrap_difference,
)
from shield_plan.sim.traffic import AgentState


def make_record(
    centers: np.ndarray,
    headings: np.ndarray | None = None,
    speeds: np.ndarray | None = None,
    steering: np.ndarray | None = None,
    agents: list[list[AgentState]] | None = None,
    logged: np.ndarray | None = None,
) -> RolloutRecord:
    centers = np.asarray(centers, dtype=float)
    n = len(centers)
    assert n == 61
    if headings is None:
        headings = np.zeros(n)
    if speeds is None:
        d = np.linalg.norm(np.diff(centers, axis=0), axis=1) / 0.1
        speeds = np.concatenate([d[:1], d])
    if steering is None:
        steering = np.zeros(n)
    if agents is None:
        agents = [[] for _ in range(60)]
    if logged is None:
        logged = np.zeros((110, 2))
        logged[49:] = centers
    return RolloutRecord(
        scenario_id="synthetic",
        traffic_mode="log_replay",
        timesteps=np.arange(49, 110),
        ego_center=centers,
        ego_heading=np.asarray(headings, dtype=float),
        ego_speed=np.asarray(speeds, dtype=float),
        ego_steering=np.asarray(steering, dtype=float),
        accel_cmd=np.zeros(60),
        agents=agents,
        logged_ego_xy=logged,
        tick_ms=np.linspace(1.0, 2.0, 60),
    )


def straight(speed: float = 10.0, start: float = 0.0) -> np.ndarray:
    t = np.arange(61) * 0.1
    return np.column_stack([start + speed * t, np.zeros(61)])


def car(x, y, heading=0.0, kind="vehicle") -> AgentState:
    length, width = (4.7, 2.0) if kind == "vehicle" else (0.7, 0.7)
    return AgentState("a", kind, x, y, heading, 0.0, 0.0, length, width)


def checker_for_synthetic(tmp_path):
    from conftest import write_synthetic_scenario

    write_synthetic_scenario(tmp_path)
    return DrivableAreaChecker(load_scenario(tmp_path / "synthetic-0001").map)


def test_no_collision_reports_clearance(tmp_path):
    agents = [[car(100.0, 0.0)] for _ in range(60)]
    rec = make_record(straight(), agents=agents)
    m = compute_scenario_metrics(rec, checker_for_synthetic(tmp_path))
    assert not m.collision
    assert m.collision_step is None
    # Gap between bumpers: 100 - 2.4385 - 2.35 at the start, shrinking by 1 m per step.
    assert m.min_clearance_m == pytest.approx(100.0 - 60.0 - 2.4385 - 2.35, abs=1e-6)


def test_collision_step_and_type(tmp_path):
    agents = [[] for _ in range(60)]
    # Ego moves 1 m per step from x=0. Put a parked car at x=30, hit around step 28.
    for k in range(60):
        agents[k] = [car(30.0, 0.0)]
    rec = make_record(straight(), agents=agents)
    m = compute_scenario_metrics(rec, checker_for_synthetic(tmp_path))
    assert m.collision
    assert m.collision_agent_type == "vehicle"
    # Contact when ego front reaches car rear: ego_x + 2.4385 = 30 - 2.35 -> ego_x = 25.21
    expected_t = 49 + math.ceil(25.2115 / 1.0 - 1e-9)
    assert m.collision_step == expected_t
    assert m.at_fault_collision
    assert not m.collision_passive
    assert m.min_clearance_m < 0.0


def test_rear_end_collision_is_passive(tmp_path):
    agents = [[] for _ in range(60)]
    centers = straight(speed=0.0)
    for k in range(60):
        # Car approaches from behind and overlaps the rear of the stopped ego at step 10.
        agents[k] = [car(-20.0 + 1.5 * (k + 1), 0.0)]
    rec = make_record(centers, speeds=np.zeros(61), agents=agents)
    m = compute_scenario_metrics(rec, checker_for_synthetic(tmp_path))
    assert m.collision
    assert m.collision_passive
    assert not m.at_fault_collision


def test_side_collision_is_not_passive(tmp_path):
    agents = [[] for _ in range(60)]
    centers = straight(speed=0.0)
    for k in range(60):
        agents[k] = [car(0.0, 10.0 - 0.9 * (k + 1), heading=-math.pi / 2)]
    rec = make_record(centers, speeds=np.zeros(61), agents=agents)
    m = compute_scenario_metrics(rec, checker_for_synthetic(tmp_path))
    assert m.collision
    assert m.at_fault_collision


def test_offroad_detection(tmp_path):
    checker = checker_for_synthetic(tmp_path)
    rec = make_record(straight())
    m = compute_scenario_metrics(rec, checker)
    assert not m.off_road and m.max_off_road_m == 0.0
    centers = straight()
    centers[30:, 1] = 5.5  # corners cross the buffered boundary at 6.25
    m = compute_scenario_metrics(make_record(centers), checker)
    assert m.off_road
    assert m.off_road_step == 49 + 30
    assert m.max_off_road_m == pytest.approx(5.5 + EGO_HALF_WIDTH - 6.25, abs=1e-6)


EGO_HALF_WIDTH = 1.967 / 2


def test_progress_moving_and_low_displacement(tmp_path):
    checker = checker_for_synthetic(tmp_path)
    logged = np.zeros((110, 2))
    logged[:, 0] = np.arange(110) * 1.0  # 1 m per step, L_ref = 60 m
    # Ego follows exactly.
    centers = np.column_stack([49.0 + np.arange(61) * 1.0, np.zeros(61)])
    m = compute_scenario_metrics(make_record(centers, logged=logged), checker)
    assert m.moving_reference
    assert m.route_progress_raw == pytest.approx(1.0)
    assert m.route_progress_clipped == pytest.approx(1.0)
    # Ego goes beyond the end: raw can exceed 1, clipped at 1.5.
    centers = np.column_stack([49.0 + np.arange(61) * 2.0, np.zeros(61)])
    m = compute_scenario_metrics(make_record(centers, logged=logged), checker)
    assert m.route_progress_raw == pytest.approx(2.0)
    assert m.route_progress_clipped == pytest.approx(1.5)
    # Ego drives backwards: clipped at 0.
    centers = np.column_stack([49.0 - np.arange(61) * 0.5, np.zeros(61)])
    m = compute_scenario_metrics(make_record(centers, logged=logged), checker)
    assert m.route_progress_raw < 0
    assert m.route_progress_clipped == 0.0
    # Low displacement reference.
    logged = np.zeros((110, 2))
    logged[49:, 0] = np.linspace(0.0, 3.0, 61)
    centers = np.column_stack([np.linspace(0.0, 2.0, 61), np.zeros(61)])
    m = compute_scenario_metrics(make_record(centers, logged=logged), checker)
    assert not m.moving_reference
    assert m.reference_length_m == pytest.approx(3.0)
    assert m.distance_travelled_m == pytest.approx(2.0)


def test_comfort_and_jerk_values(tmp_path):
    checker = checker_for_synthetic(tmp_path)
    # Constant speed: comfortable.
    rec = make_record(straight(), speeds=np.full(61, 10.0))
    m = compute_scenario_metrics(rec, checker)
    assert not m.comfort_violation
    assert m.rms_lon_jerk == pytest.approx(0.0)
    # Speed increases by 0.3 m/s per step: a_lon = 3.0 > 2.40.
    speeds = 5.0 + 0.3 * np.arange(61)
    m = compute_scenario_metrics(make_record(straight(), speeds=speeds), checker)
    assert m.max_lon_accel == pytest.approx(3.0)
    assert m.comfort_violation
    # Braking at -4.5 m/s^2 violates the lower bound.
    speeds = np.maximum(10.0 - 0.45 * np.arange(61), 0.0)
    m = compute_scenario_metrics(make_record(straight(), speeds=speeds), checker)
    assert m.min_lon_accel == pytest.approx(-4.5)
    assert m.comfort_violation


def test_jerk_rms_and_p95():
    # Acceleration alternates 0, 1, 0, 1 ... -> jerk magnitude 10.
    speeds = np.zeros(61)
    a = np.array([0.1 * (k % 2) for k in range(60)])
    speeds[1:] = np.cumsum(a)
    rec = make_record(straight(speed=0.0), speeds=speeds)
    rec.initial_accel = (0.0, 0.0)
    a_lon, _, j_lon, _, _ = dynamics_series(rec)
    assert a_lon[:4] == pytest.approx([0.0, 1.0, 0.0, 1.0])
    assert np.abs(j_lon[1:5]) == pytest.approx([10.0, 10.0, 10.0, 10.0])


def test_lateral_acceleration_and_yaw_rate(tmp_path):
    checker = checker_for_synthetic(tmp_path)
    # Constant steer with v=10: a_lat = 100 * tan(delta) / 2.85.
    delta = 0.1
    rec = make_record(straight(), speeds=np.full(61, 10.0), steering=np.full(61, delta))
    m = compute_scenario_metrics(rec, checker)
    assert m.max_lat_accel == pytest.approx(100.0 * math.tan(delta) / 2.85)
    assert not m.comfort_violation or m.max_lat_accel > 4.89
    delta = 0.2
    rec = make_record(straight(), speeds=np.full(61, 10.0), steering=np.full(61, delta))
    m = compute_scenario_metrics(rec, checker)
    assert m.max_lat_accel > 4.89
    assert m.comfort_violation


def test_shield_intervention_metrics(tmp_path):
    checker = checker_for_synthetic(tmp_path)
    rec = make_record(straight())
    m = compute_scenario_metrics(rec, checker)
    assert m.shield_intervention_tick_rate == 0.0 and not m.shield_intervened
    rec.shielded = True
    rec.proposed_control = np.zeros((60, 2))
    rec.executed_control = np.zeros((60, 2))
    rec.executed_control[5, 0] = 0.5
    rec.executed_control[6, 1] = 5e-4  # below the 1e-3 tolerance
    rec.fallback_used = np.zeros(60, dtype=bool)
    rec.fallback_used[10] = True
    m = compute_scenario_metrics(rec, checker)
    assert m.shield_intervened
    assert m.shield_intervention_tick_rate == pytest.approx(2 / 60)
    assert m.fallback_tick_rate == pytest.approx(1 / 60)


def test_bootstrap_ci_is_deterministic_and_brackets_mean():
    rng = np.random.default_rng(1)
    x = rng.normal(5.0, 1.0, 500)
    a = bootstrap_ci(x)
    b = bootstrap_ci(x)
    assert a == b
    assert a[0] < x.mean() < a[1]
    assert 0.1 < a[1] - a[0] < 0.3
    # Constant data gives a degenerate interval.
    assert bootstrap_ci(np.ones(20)) == (1.0, 1.0)


def test_paired_bootstrap_difference():
    a = np.array([0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0] * 10)
    b = np.zeros_like(a)
    diff, lo, hi = paired_bootstrap_difference(a, b)
    assert diff == pytest.approx(a.mean())
    assert lo > 0.0
    same = paired_bootstrap_difference(a, a)
    assert same == (0.0, 0.0, 0.0)
    with pytest.raises(ValueError):
        paired_bootstrap_difference(a, a[:3])


def test_aggregate_splits_moving_and_low_displacement(tmp_path):
    checker = checker_for_synthetic(tmp_path)
    logged = np.zeros((110, 2))
    logged[:, 0] = np.arange(110) * 1.0
    m1 = compute_scenario_metrics(make_record(straight(speed=10.0), logged=logged), checker)
    logged_short = np.zeros((110, 2))
    m2 = compute_scenario_metrics(
        make_record(straight(speed=0.0), speeds=np.zeros(61), logged=logged_short), checker
    )
    agg = aggregate_metrics([m1, m2])
    assert agg["num_scenarios"] == 2
    assert agg["num_moving_reference"] == 1
    assert agg["num_low_displacement"] == 1
    assert agg["collision_rate"] == 0.0


def test_real_sample_marker_available():
    if REAL_SAMPLE.is_dir():
        assert len(find_scenario_dirs(REAL_SAMPLE)) == 40
