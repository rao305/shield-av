"""Gate G2 safety-invariant tests for the safety shield on synthetic adversarial scenes."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from shield_plan.data.av2 import find_scenario_dirs, load_scenario
from shield_plan.data.schema import (
    AgentTrack,
    DrivableArea,
    LaneSegment,
    Scenario,
    ScenarioMap,
)
from shield_plan.planners.rule_based import RuleBasedPlanner
from shield_plan.shield.safety_shield import ShieldedPlanner
from shield_plan.sim.engine import ClosedLoopSimulator, ConstantVelocityPlanner, PlanResult
from shield_plan.sim.metrics import aggregate_metrics

REAL_SAMPLE = Path(__file__).resolve().parents[1] / "data" / "av2_sample" / "val"
T = 110
DT = 0.1


def _track(track_id, object_type, xy, heading, velocity):
    return AgentTrack(
        track_id=track_id,
        object_type=object_type,
        object_category=1,
        xy=np.asarray(xy, dtype=np.float64),
        heading=np.asarray(heading, dtype=np.float64),
        velocity=np.asarray(velocity, dtype=np.float64),
        observed=np.ones(T, dtype=bool),
        present=np.ones(T, dtype=bool),
    )


def _straight_track(track_id, object_type, x0, y0, vx, vy=0.0):
    t = np.arange(T) * DT
    xy = np.column_stack([x0 + vx * t, y0 + vy * t])
    heading = np.full(T, math.atan2(vy, vx) if (vx or vy) else 0.0)
    vel = np.tile([vx, vy], (T, 1))
    return _track(track_id, object_type, xy, heading, vel)


def _map(half_width=6.0):
    xs = np.arange(-60.0, 400.0, 5.0)
    lane = LaneSegment(
        lane_id=1,
        lane_type="VEHICLE",
        is_intersection=False,
        centerline=np.column_stack([xs, np.zeros_like(xs)]),
        left_boundary=np.column_stack([xs, np.full_like(xs, 3.0)]),
        right_boundary=np.column_stack([xs, np.full_like(xs, -3.0)]),
    )
    area = DrivableArea(
        area_id=10,
        boundary=np.array(
            [
                [-60.0, -half_width],
                [400.0, -half_width],
                [400.0, half_width],
                [-60.0, half_width],
                [-60.0, -half_width],
            ]
        ),
    )
    return ScenarioMap(lane_segments={1: lane}, drivable_areas=[area], pedestrian_crossings=[])


def _scenario(tracks, scenario_id="synthetic", half_width=6.0):
    return Scenario(
        scenario_id=scenario_id,
        city="pittsburgh",
        focal_track_id="AV",
        tracks={t.track_id: t for t in tracks},
        map=_map(half_width),
    )


def cut_in_scenario():
    """A car in the left adjacent lane cuts into the ego lane ahead of the ego."""
    ego = _straight_track("AV", "vehicle", 0.0, 0.0, 10.0)
    t = np.arange(T) * DT
    x = 18.0 + 8.0 * t
    y = np.full(T, 3.6)
    start, end = 5.0, 6.5
    blend = np.clip((t - start) / (end - start), 0.0, 1.0)
    y = 3.6 * (1.0 - 0.5 * (1.0 - np.cos(np.pi * blend)))
    vx = np.gradient(x, DT)
    vy = np.gradient(y, DT)
    heading = np.arctan2(vy, vx)
    cut = _track("cut", "vehicle", np.column_stack([x, y]), heading, np.column_stack([vx, vy]))
    return _scenario([ego, cut], "cut-in")


def lead_braking_scenario():
    """A lead vehicle cruises, then slams the brakes to a stop."""
    ego = _straight_track("AV", "vehicle", 0.0, 0.0, 10.0)
    t = np.arange(T) * DT
    x = np.empty(T)
    v = np.empty(T)
    pos, speed = 25.0, 10.0
    for i in range(T):
        x[i], v[i] = pos, speed
        if t[i] >= 5.0:
            speed = max(0.0, speed - 6.0 * DT)
        pos += speed * DT
    lead = _track(
        "lead",
        "vehicle",
        np.column_stack([x, np.zeros(T)]),
        np.zeros(T),
        np.column_stack([v, np.zeros(T)]),
    )
    return _scenario([ego, lead], "lead-braking")


def crossing_scenario():
    """A vehicle crosses the ego path perpendicularly at the moment the ego arrives."""
    ego = _straight_track("AV", "vehicle", 0.0, 0.0, 10.0)
    t = np.arange(T) * DT
    t_cross = 7.0
    x_cross = 10.0 * t_cross
    y = -4.0 * (t_cross - t) - 12.0 + 12.0
    y = 6.0 * (t - t_cross)
    cross = _track(
        "cross",
        "vehicle",
        np.column_stack([np.full(T, x_cross), y]),
        np.full(T, math.pi / 2),
        np.tile([0.0, 6.0], (T, 1)),
    )
    return _scenario([ego, cross], "crossing")


class DriftPlanner:
    """Drives straight along a line that angles off the road to the left."""

    def __init__(self, angle_deg=6.0):
        self.angle = math.radians(angle_deg)

    def reset(self, scenario):
        ego = scenario.ego
        self.origin = ego.xy[49].copy()
        self.heading = float(ego.heading[49]) + self.angle
        self.speed = 10.0

    def plan(self, observation):
        ks = np.arange(observation.step, 61, dtype=np.float64)
        direction = np.array([math.cos(self.heading), math.sin(self.heading)])
        pts = self.origin[None, :] + np.outer(ks * DT * self.speed, direction)
        return PlanResult(
            trajectory=np.column_stack(
                [pts, np.full(len(ks), self.heading), np.full(len(ks), self.speed)]
            )
        )


def _run(scenario, planner, mode="log_replay"):
    return ClosedLoopSimulator(mode).rollout(scenario, planner)


def test_cut_in_pure_planner_collides_and_shield_prevents_it():
    scenario = cut_in_scenario()
    pure = _run(scenario, ConstantVelocityPlanner())
    assert pure.metrics.collision
    shielded = ShieldedPlanner(ConstantVelocityPlanner())
    result = _run(scenario, shielded)
    assert not result.metrics.collision
    assert any(i.intervened for i in shielded.interventions)


def test_lead_braking_shield_stops_without_collision():
    scenario = lead_braking_scenario()
    pure = _run(scenario, ConstantVelocityPlanner())
    assert pure.metrics.collision
    shielded = ShieldedPlanner(ConstantVelocityPlanner())
    result = _run(scenario, shielded)
    assert not result.metrics.collision
    assert any(i.intervened for i in shielded.interventions)
    assert result.record.ego_speed[-1] < 1.0 or result.metrics.min_clearance_m > 0.0


def test_crossing_traffic_shield_yields_without_collision():
    scenario = crossing_scenario()
    pure = _run(scenario, ConstantVelocityPlanner())
    assert pure.metrics.collision
    shielded = ShieldedPlanner(ConstantVelocityPlanner())
    result = _run(scenario, shielded)
    assert not result.metrics.collision
    assert any(i.intervened for i in shielded.interventions)


def test_off_road_drift_shield_keeps_ego_on_road():
    scenario = _scenario([_straight_track("AV", "vehicle", 0.0, 0.0, 10.0)], "drift")
    pure = _run(scenario, DriftPlanner())
    assert pure.metrics.off_road
    shielded = ShieldedPlanner(DriftPlanner())
    result = _run(scenario, shielded)
    assert not result.metrics.off_road
    reasons = {i.reason for i in shielded.interventions if i.intervened}
    assert "off_road" in reasons


def test_safe_proposal_passes_through_unchanged():
    scenario = _scenario([_straight_track("AV", "vehicle", 0.0, 0.0, 8.0)], "safe")
    base = RuleBasedPlanner()
    shielded = ShieldedPlanner(RuleBasedPlanner())
    base_result = _run(scenario, base)
    shield_result = _run(scenario, shielded)
    ticks = shielded.interventions[-60:]
    assert not any(i.intervened for i in ticks)
    assert all(i.reason == "none" and i.fallback_mode == "passthrough" for i in ticks)
    np.testing.assert_allclose(shield_result.record.ego_center, base_result.record.ego_center)


def test_shield_returns_identical_trajectory_when_safe():
    scenario = _scenario([_straight_track("AV", "vehicle", 0.0, 0.0, 8.0)], "safe2")
    base = ConstantVelocityPlanner()
    shield = ShieldedPlanner(base)
    shield.reset(scenario)
    from shield_plan.sim.engine import Observation
    from shield_plan.sim.kinematics import initial_state_from_log
    from shield_plan.sim.traffic import TrafficSimulator

    state = initial_state_from_log(scenario.ego.xy, scenario.ego.heading, scenario.ego.velocity)
    obs = Observation(
        scenario,
        1,
        49,
        state,
        np.array(state.center),
        TrafficSimulator(scenario).agents_at(49),
        "log_replay",
    )
    proposal = base.plan(obs)
    result = shield.plan(obs)
    np.testing.assert_array_equal(result.trajectory, proposal.trajectory)
    assert shield.interventions[-1].intervened is False


def test_kinematic_limits_are_respected_by_shield_output():
    scenario = lead_braking_scenario()
    result = _run(scenario, ShieldedPlanner(ConstantVelocityPlanner()))
    accel = result.record.accel_cmd
    assert np.all(accel >= -4.0 - 1e-9) and np.all(accel <= 4.0 + 1e-9)
    assert np.all(np.abs(result.record.ego_steering) <= 0.6 + 1e-9)


def test_ablation_toggles_disable_checks():
    from shield_plan.shield.safety_shield import SafetyShield

    scenario = _scenario([_straight_track("AV", "vehicle", 0.0, 0.0, 10.0)], "drift2")
    shield = SafetyShield(enable_offroad_check=False, enable_collision_check=False)
    result = _run(scenario, ShieldedPlanner(DriftPlanner(), shield))
    assert result.metrics.off_road


def test_shield_latency_is_well_under_10_ms():
    scenarios = [
        cut_in_scenario(),
        lead_braking_scenario(),
        crossing_scenario(),
        _scenario([_straight_track("AV", "vehicle", 0.0, 0.0, 10.0)], "drift3"),
    ]
    times = []
    shield_times = []
    for sc in scenarios:
        planner = ShieldedPlanner(ConstantVelocityPlanner())
        result = _run(sc, planner)
        times.extend(result.record.tick_ms.tolist())
        shield_times.extend(i.shield_ms for i in planner.interventions[-60:])
    assert np.percentile(shield_times, 50) < 5.0
    assert np.percentile(shield_times, 95) < 10.0


needs_real = pytest.mark.skipif(
    not REAL_SAMPLE.is_dir(), reason="local Argoverse 2 sample not available"
)


def _evaluate(scenarios, factory, mode):
    sim = ClosedLoopSimulator(mode)
    metrics, ticks = [], []
    for sc in scenarios:
        result = sim.rollout(sc, factory())
        metrics.append(result.metrics)
        ticks.extend(result.record.tick_ms.tolist())
    return aggregate_metrics(metrics, np.array(ticks))


@pytest.mark.real_data
@needs_real
@pytest.mark.parametrize("mode", ["log_replay", "reactive"])
def test_real_data_shield_reduces_constant_velocity_failures(mode):
    scenarios = [load_scenario(p) for p in find_scenario_dirs(REAL_SAMPLE)]
    assert len(scenarios) == 40
    cv = _evaluate(scenarios, ConstantVelocityPlanner, mode)
    cv_shield = _evaluate(scenarios, lambda: ShieldedPlanner(ConstantVelocityPlanner()), mode)
    rule = _evaluate(scenarios, RuleBasedPlanner, mode)
    assert cv_shield["collision_rate"] <= 0.5 * cv["collision_rate"]
    assert cv_shield["off_road_rate"] < cv["off_road_rate"]
    assert rule["off_road_rate"] <= cv["off_road_rate"]


def test_kinematic_check_ignores_steering_requests_at_walking_speed():
    from shield_plan.shield.checks import check_kinematics
    from shield_plan.shield.rollout import Rollout

    def rollout(speed: float, steer_request: float) -> Rollout:
        return Rollout(
            center=np.zeros((1, 4, 2)),
            heading=np.zeros((1, 4)),
            speed=np.full((1, 4), speed),
            steering=np.zeros((1, 4)),
            accel_cmd=np.zeros((1, 3)),
            steer_cmd=np.full((1, 3), steer_request),
        )

    assert not check_kinematics(rollout(0.2, 0.9))[0]
    assert check_kinematics(rollout(8.0, 0.9))[0]
    assert not check_kinematics(rollout(8.0, 0.3))[0]
    fast_accel = rollout(8.0, 0.0)
    fast_accel.accel_cmd[0, 1] = 6.0
    assert check_kinematics(fast_accel)[0]
