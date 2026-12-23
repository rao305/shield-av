"""Closed-loop replay traces for the 2D bird's-eye viewer."""

from __future__ import annotations

import numpy as np

from shield_plan.data.schema import COLLISION_OBJECT_TYPES, Scenario
from shield_plan.evaluation.benchmark import make_planner
from shield_plan.shield.safety_shield import ShieldedPlanner
from shield_plan.sim.engine import ROLLOUT_START, ClosedLoopSimulator
from shield_plan.sim.geometry import (
    EGO_LENGTH,
    EGO_WIDTH,
    box_corners,
    signed_box_distance,
)
from shield_plan.sim.metrics import dynamics_series
from shield_plan.sim.traffic import TrafficSimulator

TRACE_PLANNERS = ("pure_learned", "learned_plus_shield", "rule_based", "log_replay_ego")
COORD_DECIMALS = 2


def _round(values, decimals: int = COORD_DECIMALS) -> list:
    arr = np.asarray(values, dtype=np.float64)
    return np.round(arr, decimals).tolist()


def map_layers(scenario: Scenario) -> dict:
    m = scenario.map
    return {
        "drivable_areas": [_round(area.boundary) for area in m.drivable_areas],
        "lane_centerlines": [
            {
                "id": int(lane.lane_id),
                "intersection": bool(lane.is_intersection),
                "xy": _round(lane.centerline),
            }
            for lane in m.lane_segments.values()
        ],
        "lane_boundaries": [
            _round(b)
            for lane in m.lane_segments.values()
            for b in (lane.left_boundary, lane.right_boundary)
        ],
        "pedestrian_crossings": [
            _round(np.vstack([c.edge1, c.edge2[::-1]])) for c in m.pedestrian_crossings
        ],
    }


def _agent_frames(scenario: Scenario, mode: str, record) -> tuple[list[dict], list[list[dict]]]:
    """Agent states per rollout index 0..60 (timesteps 49..109), and the per-step list."""
    traffic = TrafficSimulator(scenario, mode, ROLLOUT_START)
    start = traffic.agents_at(ROLLOUT_START)
    per_step = [start, *record.agents]
    tracks: dict[str, dict] = {}
    frames: list[list[dict]] = []
    for agents in per_step:
        frame = []
        for a in agents:
            if a.object_type not in COLLISION_OBJECT_TYPES:
                continue
            tracks.setdefault(
                a.track_id,
                {
                    "id": a.track_id,
                    "type": a.object_type,
                    "length": round(float(a.length), 2),
                    "width": round(float(a.width), 2),
                },
            )
            frame.append(
                {
                    "id": a.track_id,
                    "x": round(float(a.x), COORD_DECIMALS),
                    "y": round(float(a.y), COORD_DECIMALS),
                    "heading": round(float(a.heading), 3),
                    "reactive": bool(a.reactive),
                }
            )
        frames.append(frame)
    return list(tracks.values()), frames


def clearance_series(record) -> list[float | None]:
    out: list[float | None] = []
    for k, agents in enumerate(record.agents):
        if not agents:
            out.append(None)
            continue
        eh = float(record.ego_heading[k + 1])
        ego = box_corners(record.ego_center[k + 1].reshape(1, 2), [eh], [EGO_LENGTH], [EGO_WIDTH])
        other = box_corners(
            np.array([[a.x, a.y] for a in agents]),
            [a.heading for a in agents],
            [a.length for a in agents],
            [a.width for a in agents],
        )
        _, signed = signed_box_distance(ego, [eh], other, [a.heading for a in agents])
        out.append(round(float(signed.min()), 3))
    return out


def planner_trace(scenario: Scenario, mode: str, name: str, weights) -> dict:
    planner = make_planner(name, weights)
    sim = ClosedLoopSimulator(traffic_mode=mode)
    result = sim.rollout(scenario, planner)
    rec = result.record
    a_lon, a_lat, _, _, _ = dynamics_series(rec)
    agents, frames = _agent_frames(scenario, mode, rec)
    trace = {
        "metrics": {
            k: v
            for k, v in result.metrics.to_dict().items()
            if k not in ("scenario_id", "traffic_mode")
        },
        "ego": {
            "length": EGO_LENGTH,
            "width": EGO_WIDTH,
            "x": _round(rec.ego_center[:, 0]),
            "y": _round(rec.ego_center[:, 1]),
            "heading": _round(rec.ego_heading, 3),
            "boxes": [
                _round(
                    box_corners(
                        rec.ego_center[k : k + 1], [rec.ego_heading[k]], [EGO_LENGTH], [EGO_WIDTH]
                    )[0]
                )
                for k in range(len(rec.ego_center))
            ],
        },
        "series": {
            "speed_m_s": _round(rec.ego_speed, 3),
            "accel_lon_m_s2": _round(a_lon, 3),
            "accel_lat_m_s2": _round(a_lat, 3),
            "accel_cmd_m_s2": _round(rec.accel_cmd, 3),
            "clearance_m": clearance_series(rec),
        },
        "agent_tracks": agents,
        "agents": frames,
    }
    if trace["metrics"].get("min_clearance_m") is not None and not np.isfinite(
        trace["metrics"]["min_clearance_m"]
    ):
        trace["metrics"]["min_clearance_m"] = None
    if isinstance(planner, ShieldedPlanner):
        ticks = planner.interventions[-len(rec.agents) :]
        diff = np.abs(rec.executed_control - rec.proposed_control)
        changed = (diff[:, 0] > 1e-3) | (diff[:, 1] > 1e-3) | rec.fallback_used
        trace["shield"] = {
            "reason": [t.reason for t in ticks],
            "fallback_mode": [t.fallback_mode for t in ticks],
            "intervened": [bool(v) for v in changed],
            "proposed_control": _round(rec.proposed_control, 3),
            "executed_control": _round(rec.executed_control, 3),
        }
    return trace


def build_replay(
    scenario: Scenario,
    mode: str,
    weights,
    planners: tuple[str, ...] = TRACE_PLANNERS,
    meta: dict | None = None,
) -> dict:
    ego = scenario.ego
    h = ego.heading
    logged_speed = ego.velocity[:, 0] * np.cos(h) + ego.velocity[:, 1] * np.sin(h)
    replay = {
        "scenario_id": scenario.scenario_id,
        "city": scenario.city,
        "traffic_mode": mode,
        "dt_s": 0.1,
        "history_timesteps": [0, ROLLOUT_START],
        "rollout_timesteps": list(range(ROLLOUT_START, 110)),
        "map": map_layers(scenario),
        "logged_av": {
            "x": _round(ego.xy[:, 0]),
            "y": _round(ego.xy[:, 1]),
            "heading": _round(ego.heading, 3),
            "speed_m_s": _round(np.nan_to_num(logged_speed), 3),
        },
        "planners": {name: planner_trace(scenario, mode, name, weights) for name in planners},
    }
    if meta and meta.get("include_other_mode"):
        other = "reactive" if mode == "log_replay" else "log_replay"
        replay["other_mode"] = {
            "traffic_mode": other,
            "planners": {name: planner_trace(scenario, other, name, weights) for name in planners},
        }
    if meta:
        replay["selection"] = meta
    return replay
