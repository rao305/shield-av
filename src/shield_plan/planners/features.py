"""Ego-centric input features for the learned imitation policy.

All features are expressed in the ego frame at the current box center: x forward, y to the
left. The layout is fixed so that training and inference build identical vectors.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from shield_plan.planners.route import RouteCenterline
from shield_plan.sim.geometry import DrivableAreaChecker
from shield_plan.sim.kinematics import DT, wrap_angle
from shield_plan.sim.traffic import AgentState

HISTORY_STEPS = 10
CENTERLINE_POINTS = 20
CENTERLINE_RANGE_M = 50.0
NUM_AGENTS = 16
PROBE_DISTANCES = (0.0, 10.0, 20.0, 30.0)
PROBE_MAX_M = 10.0
PROBE_STEP_M = 0.5

AGENT_TYPES = (
    "vehicle",
    "bus",
    "pedestrian",
    "cyclist",
    "motorcyclist",
    "riderless_bicycle",
    "static",
    "construction",
    "unknown",
)

# Ego: speed, accel, yaw rate, and (dx, dy, dheading) for each of the last 10 steps.
EGO_DIM = 3 + 3 * HISTORY_STEPS
CENTERLINE_DIM = CENTERLINE_POINTS * 4
AGENT_FEATURES = 7 + len(AGENT_TYPES) + 1 + 2
AGENTS_DIM = NUM_AGENTS * AGENT_FEATURES
PROBE_DIM = 2 * len(PROBE_DISTANCES)
FEATURE_DIM = EGO_DIM + CENTERLINE_DIM + AGENTS_DIM + PROBE_DIM
OUTPUT_STEPS = 30


@dataclass
class EgoHistory:
    """Recent ego box-center poses and speeds, oldest first, including the current state."""

    xy: np.ndarray  # (N, 2)
    heading: np.ndarray  # (N,)
    speed: np.ndarray  # (N,)


def to_ego_frame(points: np.ndarray, origin: np.ndarray, heading: float) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2) - np.asarray(origin)[None, :]
    c, s = np.cos(heading), np.sin(heading)
    return np.column_stack([c * pts[:, 0] + s * pts[:, 1], -s * pts[:, 0] + c * pts[:, 1]])


def from_ego_frame(points: np.ndarray, origin: np.ndarray, heading: float) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    c, s = np.cos(heading), np.sin(heading)
    x = c * pts[:, 0] - s * pts[:, 1]
    y = s * pts[:, 0] + c * pts[:, 1]
    return np.column_stack([x, y]) + np.asarray(origin)[None, :]


def ego_features(history: EgoHistory) -> np.ndarray:
    xy = np.asarray(history.xy, dtype=np.float64).reshape(-1, 2)
    heading = np.asarray(history.heading, dtype=np.float64).reshape(-1)
    speed = np.asarray(history.speed, dtype=np.float64).reshape(-1)
    n = len(xy)
    out = np.zeros(EGO_DIM)
    out[0] = speed[-1]
    if n >= 2:
        out[1] = (speed[-1] - speed[-2]) / DT
        out[2] = float(wrap_angle(heading[-1] - heading[-2])) / DT
    origin = xy[-1]
    h0 = heading[-1]
    for k in range(1, HISTORY_STEPS + 1):
        idx = max(n - 1 - k, 0)
        base = 3 + 3 * (k - 1)
        rel = to_ego_frame(xy[idx : idx + 1], origin, h0)[0]
        out[base] = rel[0]
        out[base + 1] = rel[1]
        out[base + 2] = float(wrap_angle(heading[idx] - h0))
    return out


def centerline_features(route: RouteCenterline, origin: np.ndarray, heading: float) -> np.ndarray:
    s0, _ = route.project(origin)
    s = s0 + np.linspace(0.0, CENTERLINE_RANGE_M, CENTERLINE_POINTS)
    pts = route.position(s)
    rel = to_ego_frame(pts, origin, heading)
    dh = wrap_angle(route.heading_at(s) - heading)
    curv = route.curvature_at(s)
    return np.column_stack([rel, dh, curv]).reshape(-1)


def agent_features(
    agents: list[AgentState],
    origin: np.ndarray,
    heading: float,
    ego_velocity: np.ndarray,
    previous_velocity: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    out = np.zeros((NUM_AGENTS, AGENT_FEATURES))
    if not agents:
        return out.reshape(-1)
    xy = np.array([[a.x, a.y] for a in agents])
    dist = np.linalg.norm(xy - np.asarray(origin)[None, :], axis=1)
    order = np.argsort(dist, kind="stable")[:NUM_AGENTS]
    rel = to_ego_frame(xy[order], origin, heading)
    c, s = np.cos(heading), np.sin(heading)
    for row, j in enumerate(order):
        a = agents[int(j)]
        vx = a.vx if np.isfinite(a.vx) else 0.0
        vy = a.vy if np.isfinite(a.vy) else 0.0
        rvx, rvy = vx - ego_velocity[0], vy - ego_velocity[1]
        dvx = c * rvx + s * rvy
        dvy = -s * rvx + c * rvy
        dh = float(wrap_angle(a.heading - heading)) if np.isfinite(a.heading) else 0.0
        feat = [rel[row, 0], rel[row, 1], dvx, dvy, np.cos(dh), np.sin(dh), dist[j]]
        onehot = [1.0 if a.object_type == t else 0.0 for t in AGENT_TYPES]
        if sum(onehot) == 0.0:
            onehot[-1] = 1.0
        prev = None if previous_velocity is None else previous_velocity.get(a.track_id)
        if prev is None:
            hvx, hvy = dvx, dvy
        else:
            prx, pry = prev[0] - ego_velocity[0], prev[1] - ego_velocity[1]
            hvx = c * prx + s * pry
            hvy = -s * prx + c * pry
        out[row] = feat + onehot + [1.0, hvx, hvy]
    return out.reshape(-1)


def probe_features(
    route: RouteCenterline,
    checker: DrivableAreaChecker | None,
    origin: np.ndarray,
) -> np.ndarray:
    """Left and right distance from the centerline to the drivable-area boundary."""
    out = np.full(PROBE_DIM, PROBE_MAX_M)
    if checker is None:
        return out
    s0, _ = route.project(origin)
    s = s0 + np.array(PROBE_DISTANCES)
    base = route.position(s)
    h = route.heading_at(s)
    offsets = np.arange(PROBE_STEP_M, PROBE_MAX_M + 1e-9, PROBE_STEP_M)
    queries = []
    for side in (1.0, -1.0):
        normal = np.stack([-np.sin(h), np.cos(h)], axis=1) * side
        queries.append(base[:, None, :] + offsets[None, :, None] * normal[:, None, :])
    pts = np.concatenate(queries, axis=0).reshape(-1, 2)
    inside = checker.points_inside(pts).reshape(2, len(PROBE_DISTANCES), len(offsets))
    for side in range(2):
        for p in range(len(PROBE_DISTANCES)):
            outside = np.flatnonzero(~inside[side, p])
            if outside.size:
                out[side * len(PROBE_DISTANCES) + p] = offsets[outside[0]] - PROBE_STEP_M
    return out


def build_features(
    history: EgoHistory,
    route: RouteCenterline,
    agents: list[AgentState],
    checker: DrivableAreaChecker | None,
    previous_velocity: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    origin = np.asarray(history.xy[-1], dtype=np.float64)
    heading = float(history.heading[-1])
    speed = float(history.speed[-1])
    ego_velocity = speed * np.array([np.cos(heading), np.sin(heading)])
    return np.concatenate(
        [
            ego_features(history),
            centerline_features(route, origin, heading),
            agent_features(agents, origin, heading, ego_velocity, previous_velocity),
            probe_features(route, checker, origin),
        ]
    )


__all__ = [
    "FEATURE_DIM",
    "OUTPUT_STEPS",
    "EgoHistory",
    "build_features",
    "from_ego_frame",
    "to_ego_frame",
]
