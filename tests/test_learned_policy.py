"""Tests for the learned imitation policy features and NumPy inference."""

from __future__ import annotations

import math
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from shield_plan.data.av2 import find_scenario_dirs, load_scenario
from shield_plan.planners.features import (
    FEATURE_DIM,
    OUTPUT_STEPS,
    EgoHistory,
    build_features,
    from_ego_frame,
    to_ego_frame,
)
from shield_plan.planners.learned import (
    LearnedPolicyPlanner,
    forward_numpy,
    init_parameters,
    load_parameters,
    parameter_count,
    save_parameters,
)
from shield_plan.planners.route import build_route
from shield_plan.shield.safety_shield import ShieldedPlanner
from shield_plan.sim.engine import ClosedLoopSimulator, Observation
from shield_plan.sim.geometry import DrivableAreaChecker
from shield_plan.sim.kinematics import initial_state_from_log
from shield_plan.sim.traffic import TrafficSimulator
from test_safety_shield import _scenario, _straight_track, cut_in_scenario

REAL_SAMPLE = Path(__file__).resolve().parents[1] / "data" / "av2_sample" / "val"


def _scene():
    scenario = cut_in_scenario()
    traffic = TrafficSimulator(scenario)
    ego = scenario.ego
    history = EgoHistory(
        xy=ego.xy[39:50].copy(), heading=ego.heading[39:50].copy(), speed=np.full(11, 10.0)
    )
    route, _ = build_route(scenario)
    checker = DrivableAreaChecker(scenario.map)
    return scenario, history, route, traffic.agents_at(49), checker


def test_feature_layout_and_shape():
    assert FEATURE_DIM == 425
    _, history, route, agents, checker = _scene()
    feats = build_features(history, route, agents, checker)
    assert feats.shape == (FEATURE_DIM,)
    assert np.all(np.isfinite(feats))
    assert feats[0] == pytest.approx(10.0)
    # The cut-in car is the only other agent, so exactly one agent slot is valid.
    agents_block = feats[33 + 80 : 33 + 80 + 304].reshape(16, 19)
    assert agents_block[:, -3].sum() == 1.0
    probes = feats[-8:]
    assert np.all(probes > 0.0)


def test_ego_frame_round_trip():
    rng = np.random.default_rng(0)
    pts = rng.normal(size=(20, 2)) * 10.0
    origin = np.array([3.0, -2.0])
    back = from_ego_frame(to_ego_frame(pts, origin, 0.7), origin, 0.7)
    np.testing.assert_allclose(back, pts, atol=1e-12)


def _transform_points(pts, angle, shift):
    c, s = math.cos(angle), math.sin(angle)
    rot = np.array([[c, -s], [s, c]])
    return np.asarray(pts) @ rot.T + shift


def test_features_are_invariant_to_rigid_transform():
    scenario, history, _, agents, _ = _scene()
    angle, shift = 1.1, np.array([120.0, -45.0])

    def transformed():
        tracks = {}
        for tid, tr in scenario.tracks.items():
            vel = _transform_points(tr.velocity, angle, np.zeros(2))
            tracks[tid] = replace(
                tr,
                xy=_transform_points(tr.xy, angle, shift),
                heading=tr.heading + angle,
                velocity=vel,
            )
        m = scenario.map
        lanes = {
            k: replace(
                ln,
                centerline=_transform_points(ln.centerline, angle, shift),
                left_boundary=_transform_points(ln.left_boundary, angle, shift),
                right_boundary=_transform_points(ln.right_boundary, angle, shift),
            )
            for k, ln in m.lane_segments.items()
        }
        areas = [
            replace(a, boundary=_transform_points(a.boundary, angle, shift))
            for a in m.drivable_areas
        ]
        new_map = replace(m, lane_segments=lanes, drivable_areas=areas)
        return replace(scenario, tracks=tracks, map=new_map)

    def feats_of(sc):
        ego = sc.ego
        speed = ego.velocity[39:50, 0] * np.cos(ego.heading[39:50]) + ego.velocity[
            39:50, 1
        ] * np.sin(ego.heading[39:50])
        history = EgoHistory(ego.xy[39:50].copy(), ego.heading[39:50].copy(), speed)
        route, _ = build_route(sc)
        agents = TrafficSimulator(sc).agents_at(49)
        return build_features(history, route, agents, DrivableAreaChecker(sc.map))

    base = feats_of(scenario)
    moved = feats_of(transformed())
    np.testing.assert_allclose(moved, base, atol=1e-6)


def test_forward_shapes_and_batching():
    params = init_parameters(1)
    rng = np.random.default_rng(3)
    x = rng.normal(size=(5, FEATURE_DIM))
    out = forward_numpy(params, x)
    assert out.shape == (5, OUTPUT_STEPS, 2)
    single = forward_numpy(params, x[2])
    assert single.shape == (1, OUTPUT_STEPS, 2)
    np.testing.assert_allclose(single[0], out[2], atol=1e-12)


def test_weights_round_trip(tmp_path):
    params = init_parameters(2)
    path = tmp_path / "w" / "weights.npz"
    save_parameters(params, path)
    loaded = load_parameters(path)
    x = np.random.default_rng(4).normal(size=(3, FEATURE_DIM))
    np.testing.assert_allclose(forward_numpy(loaded, x), forward_numpy(params, x), atol=1e-5)
    assert parameter_count() > 50_000


def test_numpy_matches_torch_forward():
    torch = pytest.importorskip("torch")
    from shield_plan.planners.learned import build_torch_model

    params = init_parameters(5)
    model = build_torch_model()
    state = model.state_dict()
    with torch.no_grad():
        for name, tensor in state.items():
            if name in params:
                tensor.copy_(torch.as_tensor(np.asarray(params[name])))
    model = model.double().eval()
    x = np.random.default_rng(6).normal(size=(8, FEATURE_DIM))
    with torch.no_grad():
        ref = model(torch.as_tensor(x, dtype=torch.float64)).numpy()
    ref = np.asarray(ref).reshape(8, OUTPUT_STEPS, 2)
    diff = np.max(np.abs(ref - forward_numpy(params, x)))
    assert diff < 1e-5


def test_learned_planner_closed_loop_and_latency():
    scenario = _scenario(
        [
            _straight_track("AV", "vehicle", 0.0, 0.0, 8.0),
            _straight_track("lead", "vehicle", 30.0, 0.0, 8.0),
        ]
    )
    planner = LearnedPolicyPlanner()
    result = ClosedLoopSimulator("log_replay").rollout(scenario, planner)
    assert result.record.ego_center.shape[0] >= 60
    ticks = np.asarray(result.record.tick_ms)
    assert np.percentile(ticks, 50) < 5.0

    shielded = ShieldedPlanner(LearnedPolicyPlanner())
    res2 = ClosedLoopSimulator("reactive").rollout(scenario, shielded)
    assert res2.metrics is not None


def test_feature_and_inference_latency_budget():
    scenario = cut_in_scenario()
    planner = LearnedPolicyPlanner()
    planner.reset(scenario)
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
    planner.plan(obs)
    times = []
    for _ in range(50):
        t0 = time.perf_counter()
        planner.plan(obs)
        times.append((time.perf_counter() - t0) * 1000.0)
    assert np.median(times) < 5.0


@pytest.mark.real_data
@pytest.mark.skipif(not REAL_SAMPLE.is_dir(), reason="local Argoverse 2 sample not available")
def test_real_scenario_features_finite():
    dirs = sorted(find_scenario_dirs(REAL_SAMPLE))[:3]
    for d in dirs:
        scenario = load_scenario(d)
        planner = LearnedPolicyPlanner()
        result = ClosedLoopSimulator("log_replay").rollout(scenario, planner)
        assert np.all(np.isfinite(result.record.ego_center))


def test_learned_planner_returns_control_and_consistent_trajectory():
    scenario = _scenario(
        [
            _straight_track("AV", "vehicle", 0.0, 0.0, 8.0),
            _straight_track("lead", "vehicle", 30.0, 0.0, 8.0),
        ]
    )
    result = ClosedLoopSimulator("log_replay").rollout(scenario, LearnedPolicyPlanner())
    planned = [p for p in result.record.planned if p is not None]
    assert planned and all(p.shape == (30, 4) for p in planned)
    # The jerk limit keeps consecutive acceleration commands close together.
    accel = result.record.executed_control[:, 0]
    assert np.all(np.abs(np.diff(accel)) <= 0.3 + 1e-6)
    assert np.all(accel <= 2.3 + 1e-6)


def test_learned_planner_resets_tracking_state_between_rollouts():
    scenario = _scenario([_straight_track("AV", "vehicle", 0.0, 0.0, 8.0)])
    planner = LearnedPolicyPlanner()
    first = ClosedLoopSimulator("log_replay").rollout(scenario, planner)
    second = ClosedLoopSimulator("log_replay").rollout(scenario, planner)
    np.testing.assert_allclose(first.record.ego_center, second.record.ego_center)
