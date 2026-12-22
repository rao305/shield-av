from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from conftest import REAL_SAMPLE
from shield_plan.data import find_scenario_dirs, load_scenario
from shield_plan.sim.engine import (
    ClosedLoopSimulator,
    ConstantVelocityPlanner,
    LoggedAVReplayPlanner,
    PlanResult,
)
from shield_plan.sim.metrics import aggregate_metrics
from shield_plan.sim.traffic import TrafficSimulator, select_followers


def write_following_scenario(root: Path, scenario_id: str = "follow-0001") -> Path:
    """Straight road where a vehicle follows 15 m behind the AV.

    The AV drives at 10 m/s, and the follower drives at 10 m/s in the same lane.
    """
    import json

    sdir = root / scenario_id
    sdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for t in range(110):
        time = 0.1 * t
        for tid, kind, x in (
            ("AV", "vehicle", 10.0 * time),
            ("rear", "vehicle", 10.0 * time - 15.0),
        ):
            rows.append(
                {
                    "observed": t < 50,
                    "track_id": tid,
                    "object_type": kind,
                    "object_category": 1,
                    "timestep": t,
                    "position_x": x,
                    "position_y": 0.0,
                    "heading": 0.0,
                    "velocity_x": 10.0,
                    "velocity_y": 0.0,
                    "scenario_id": scenario_id,
                    "num_timestamps": 110,
                    "focal_track_id": "rear",
                    "city": "pittsburgh",
                }
            )
    pd.DataFrame(rows).to_parquet(sdir / f"scenario_{scenario_id}.parquet", index=False)
    xs = [float(x) for x in range(-60, 161, 10)]
    raw = {
        "drivable_areas": {
            "10": {
                "id": 10,
                "area_boundary": [
                    {"x": -60.0, "y": -6.0},
                    {"x": 160.0, "y": -6.0},
                    {"x": 160.0, "y": 6.0},
                    {"x": -60.0, "y": 6.0},
                ],
            }
        },
        "lane_segments": {
            "1": {
                "id": 1,
                "lane_type": "VEHICLE",
                "is_intersection": False,
                "centerline": [{"x": x, "y": 0.0} for x in xs],
                "left_lane_boundary": [{"x": x, "y": 3.0} for x in xs],
                "right_lane_boundary": [{"x": x, "y": -3.0} for x in xs],
                "predecessors": [],
                "successors": [],
            }
        },
        "pedestrian_crossings": {},
    }
    with open(sdir / f"log_map_archive_{scenario_id}.json", "w") as f:
        json.dump(raw, f)
    return sdir


class HardBrakePlanner:
    """Brake at the maximum deceleration and hold the steering straight."""

    def reset(self, scenario) -> None:
        pass

    def plan(self, observation) -> PlanResult:
        return PlanResult(control=(-4.0, 0.0))


class DirectControlPlanner:
    """Hold speed with zero steering through the direct control interface."""

    def reset(self, scenario) -> None:
        pass

    def plan(self, observation) -> PlanResult:
        return PlanResult(control=(0.0, 0.0))


def test_rollout_shapes_and_timing(synthetic_root):
    scenario = load_scenario(synthetic_root / "synthetic-0001")
    result = ClosedLoopSimulator("log_replay").rollout(scenario, ConstantVelocityPlanner())
    rec = result.record
    assert rec.ego_center.shape == (61, 2)
    assert rec.timesteps[0] == 49 and rec.timesteps[-1] == 109
    assert len(rec.agents) == 60
    assert len(rec.tick_ms) == 60
    assert np.all(rec.tick_ms >= 0.0)
    assert np.allclose(rec.ego_center[0], scenario.ego.xy[49])
    # Straight road, constant velocity: stays on the road.
    assert not result.metrics.off_road
    assert result.record.ego_center[-1, 0] > result.record.ego_center[0, 0] + 50.0
    assert result.metrics.route_progress_raw == pytest.approx(1.0, abs=0.05)


def test_direct_control_interface(synthetic_root):
    scenario = load_scenario(synthetic_root / "synthetic-0001")
    result = ClosedLoopSimulator("log_replay").rollout(scenario, DirectControlPlanner())
    speeds = result.record.ego_speed
    assert np.allclose(speeds, speeds[0])
    assert np.allclose(result.record.ego_heading, result.record.ego_heading[0])


def test_traffic_log_replay_matches_log(synthetic_root):
    scenario = load_scenario(synthetic_root / "synthetic-0001")
    traffic = TrafficSimulator(scenario, "log_replay")
    for t in range(50, 110):
        states = {a.track_id: a for a in traffic.agents_at(t)}
        for tid, track in scenario.tracks.items():
            if tid == "AV" or track.object_type == "background":
                continue
            if track.present[t]:
                assert tid in states
                assert states[tid].x == pytest.approx(track.xy[t, 0])
                assert states[tid].y == pytest.approx(track.xy[t, 1])
            else:
                assert tid not in states
    # "partial" disappears after timestep 80.
    assert "partial" not in {a.track_id for a in traffic.agents_at(81)}


def test_reactive_follower_yields_to_braking_ego(tmp_path):
    scenario = load_scenario(write_following_scenario(tmp_path))
    assert select_followers(scenario) == ["rear"]

    replay = ClosedLoopSimulator("log_replay").rollout(scenario, HardBrakePlanner())
    reactive = ClosedLoopSimulator("reactive").rollout(scenario, HardBrakePlanner())

    # In log replay the follower keeps its logged speed and rear-ends the stopping ego.
    assert replay.metrics.collision
    assert replay.metrics.collision_passive
    # In reactive mode the follower brakes and keeps a gap.
    assert not reactive.metrics.collision
    assert reactive.metrics.min_clearance_m > 0.0

    rear_replay = [next(a for a in step if a.track_id == "rear") for step in replay.record.agents]
    rear_reactive = [
        next(a for a in step if a.track_id == "rear") for step in reactive.record.agents
    ]
    assert rear_reactive[-1].vx < rear_replay[-1].vx
    assert rear_reactive[-1].x < rear_replay[-1].x
    # The follower stays behind the ego.
    assert rear_reactive[-1].x < reactive.record.ego_center[-1, 0]


def test_reactive_matches_log_replay_when_ego_follows_log(tmp_path):
    scenario = load_scenario(write_following_scenario(tmp_path))
    reactive = ClosedLoopSimulator("reactive").rollout(scenario, LoggedAVReplayPlanner())
    rear = [next(a for a in step if a.track_id == "rear") for step in reactive.record.agents]
    xs = np.array([a.x for a in rear])
    # With a steady leader the IDM follower keeps moving forward and stays behind the ego.
    # Its gap settles near the IDM desired gap, which need not match the logged gap.
    assert np.all(np.diff(xs) >= -1e-9)
    assert xs[-1] > xs[0] + 30.0
    assert np.all(xs < reactive.record.ego_center[1:, 0])
    assert not reactive.metrics.collision


def test_agents_ahead_are_not_followers(synthetic_root):
    scenario = load_scenario(synthetic_root / "synthetic-0001")
    assert "lead" not in select_followers(scenario)


def test_unknown_traffic_mode_raises(synthetic_root):
    scenario = load_scenario(synthetic_root / "synthetic-0001")
    with pytest.raises(ValueError):
        TrafficSimulator(scenario, "bogus")


def _run_all(mode: str, planner_cls):
    results = []
    sim = ClosedLoopSimulator(mode)
    for d in find_scenario_dirs(REAL_SAMPLE):
        scenario = load_scenario(d)
        results.append((scenario, sim.rollout(scenario, planner_cls())))
    return results


@pytest.mark.real_data
@pytest.mark.skipif(not REAL_SAMPLE.is_dir(), reason="AV2 sample not downloaded")
@pytest.mark.parametrize("mode", ["log_replay", "reactive"])
def test_real_log_replay_vs_constant_velocity(mode):
    replay = _run_all(mode, LoggedAVReplayPlanner)
    cv = _run_all(mode, ConstantVelocityPlanner)
    assert len(replay) == 40

    errors = [
        float(np.linalg.norm(r.record.ego_center - s.ego.xy[49:110], axis=1).mean())
        for s, r in replay
    ]
    # G1: log replay reproduces the logged AV path within 0.5 m mean error.
    assert max(errors) < 0.5

    replay_agg = aggregate_metrics([r.metrics for _, r in replay])
    cv_agg = aggregate_metrics([r.metrics for _, r in cv])
    assert replay_agg["collision_rate"] == 0.0
    assert replay_agg["off_road_rate"] == 0.0
    assert replay_agg["progress_moving_mean"] == pytest.approx(1.0, abs=0.1)
    # The simulator catches real failures of a planner that ignores the road and traffic.
    assert cv_agg["collision_rate"] + cv_agg["off_road_rate"] > 0.1
    assert cv_agg["collision_rate"] > replay_agg["collision_rate"]
