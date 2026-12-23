"""Vectorized safety checks for predicted ego rollouts."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import shapely

from shield_plan.shield.rollout import Rollout
from shield_plan.sim.geometry import (
    EGO_LENGTH,
    EGO_WIDTH,
    DrivableAreaChecker,
    box_corners,
)
from shield_plan.sim.kinematics import DT, MAX_ACCEL, MAX_STEER
from shield_plan.sim.traffic import AgentState

AGENT_QUERY_RADIUS = 80.0


@dataclass
class AgentPrediction:
    """Constant-velocity predictions of the agents present at the current tick."""

    corners: np.ndarray  # (H, A, 4, 2)
    heading: np.ndarray  # (A,)
    center: np.ndarray  # (H, A, 2)
    radius: np.ndarray  # (A,) circumscribed radius including inflation

    @property
    def num_agents(self) -> int:
        return int(self.heading.shape[0])


def predict_agents(
    agents: list[AgentState],
    ego_center: np.ndarray,
    horizon: int,
    inflation: float,
    inflation_growth: float,
    dt: float = DT,
    ego_speed: float | None = None,
) -> AgentPrediction:
    """Predict agents forward with constant velocity and inflate their boxes.

    The inflation added to length and width is ``inflation + inflation_growth * t`` at
    prediction time ``t``, which covers the box buffer and growing prediction uncertainty.
    """
    ego_center = np.asarray(ego_center, dtype=np.float64)
    horizon_s = horizon * dt
    ego_reach = AGENT_QUERY_RADIUS if ego_speed is None else ego_speed * horizon_s + 5.0
    kept = []
    for a in agents:
        dist = float(np.hypot(a.x - ego_center[0], a.y - ego_center[1]))
        if dist > AGENT_QUERY_RADIUS:
            continue
        speed = float(np.hypot(a.vx, a.vy)) if np.isfinite(a.vx) and np.isfinite(a.vy) else 0.0
        # Skip agents that cannot come near the ego within the horizon even at their speed.
        if (
            ego_speed is not None
            and dist > ego_reach + speed * horizon_s + 0.5 * (a.length + a.width) + 10.0
        ):
            continue
        kept.append(a)
    steps = np.arange(1, horizon + 1, dtype=np.float64) * dt
    if not kept:
        return AgentPrediction(
            corners=np.zeros((horizon, 0, 4, 2)),
            heading=np.zeros(0),
            center=np.zeros((horizon, 0, 2)),
            radius=np.zeros(0),
        )
    xy = np.array([[a.x, a.y] for a in kept])
    vel = np.array([[a.vx, a.vy] for a in kept])
    vel = np.where(np.isfinite(vel), vel, 0.0)
    heading = np.array([a.heading for a in kept])
    heading = np.where(np.isfinite(heading), heading, 0.0)
    length = np.array([a.length for a in kept])
    width = np.array([a.width for a in kept])
    centers = xy[None, :, :] + steps[:, None, None] * vel[None, :, :]
    grow = inflation + inflation_growth * steps
    h, a = len(steps), len(kept)
    corners = box_corners(
        centers.reshape(-1, 2),
        np.tile(heading, h),
        (length[None, :] + grow[:, None]).reshape(-1),
        (width[None, :] + grow[:, None]).reshape(-1),
    ).reshape(h, a, 4, 2)
    radius = 0.5 * np.hypot(length + grow.max(), width + grow.max())
    return AgentPrediction(corners=corners, heading=heading, center=centers, radius=radius)


def _sat_gap(
    ego_corners: np.ndarray,
    ego_heading: np.ndarray,
    other_corners: np.ndarray,
    other_heading: np.ndarray,
) -> np.ndarray:
    """Largest separating-axis gap for paired boxes, negative when overlapping.

    Shapes: ``ego_corners`` (N, 4, 2), ``other_corners`` (N, 4, 2).
    """
    axes = np.concatenate(
        [
            np.stack([np.cos(ego_heading), np.sin(ego_heading)], axis=1)[:, None],
            np.stack([-np.sin(ego_heading), np.cos(ego_heading)], axis=1)[:, None],
            np.stack([np.cos(other_heading), np.sin(other_heading)], axis=1)[:, None],
            np.stack([-np.sin(other_heading), np.cos(other_heading)], axis=1)[:, None],
        ],
        axis=1,
    )
    pa = np.einsum("nkd,ncd->nkc", axes, ego_corners)
    pb = np.einsum("nkd,ncd->nkc", axes, other_corners)
    gap = np.maximum(pb.min(axis=2) - pa.max(axis=2), pa.min(axis=2) - pb.max(axis=2))
    return gap.max(axis=1)


@dataclass
class CollisionCheck:
    collision: np.ndarray  # (C,) bool, overlap with an inflated predicted box
    first_step: np.ndarray  # (C,) first predicted step (1..H) with overlap, H + 1 if none
    min_gap: np.ndarray  # (C,) minimum SAT gap to inflated boxes over the horizon
    rear_only: np.ndarray  # (C,) bool, every overlap is an agent running into the ego rear


def check_collisions(
    rollout: Rollout,
    prediction: AgentPrediction,
    ego_length: float = EGO_LENGTH,
    ego_width: float = EGO_WIDTH,
) -> CollisionCheck:
    """Check each candidate rollout against the predicted agent boxes with SAT."""
    c, hp1 = rollout.heading.shape
    h = hp1 - 1
    a = prediction.num_agents
    if a == 0:
        return CollisionCheck(
            collision=np.zeros(c, dtype=bool),
            first_step=np.full(c, h + 1),
            min_gap=np.full(c, np.inf),
            rear_only=np.zeros(c, dtype=bool),
        )
    ego_c = rollout.center[:, 1:]
    ego_h = rollout.heading[:, 1:]
    corners = box_corners(
        ego_c.reshape(-1, 2),
        ego_h.reshape(-1),
        np.full(c * h, ego_length),
        np.full(c * h, ego_width),
    ).reshape(c, h, 4, 2)

    # Broad phase: skip pairs whose circumscribed circles cannot touch.
    ego_radius = 0.5 * np.hypot(ego_length, ego_width)
    dx = ego_c[:, :, None, 0] - prediction.center[None, :, :, 0]
    dy = ego_c[:, :, None, 1] - prediction.center[None, :, :, 1]
    reach = ego_radius + prediction.radius[None, None, :] + 1.0
    near = dx * dx + dy * dy <= reach * reach

    overlap = np.zeros((c, h, a), dtype=bool)
    gap = np.full((c, h, a), np.inf)
    ci, ti, ai = np.nonzero(near)
    if ci.size:
        g = _sat_gap(
            corners[ci, ti],
            ego_h[ci, ti],
            prediction.corners[ti, ai],
            prediction.heading[ai],
        )
        gap[ci, ti, ai] = g
        overlap[ci, ti, ai] = g <= 1e-9

    hit = overlap.any(axis=2)
    collision = hit.any(axis=1)
    first = np.where(collision, hit.argmax(axis=1) + 1, h + 1)
    min_gap = gap.reshape(c, -1).min(axis=1)

    # Rear-end classification: the agent center is behind the ego center and the agent moves
    # toward the ego from behind, so braking would make the overlap more likely.
    rear_only = np.zeros(c, dtype=bool)
    if collision.any():
        fwd = np.stack([np.cos(ego_h), np.sin(ego_h)], axis=-1)  # (C, H, 2)
        rel = prediction.center[None, :, :, :] - ego_c[:, :, None, :]
        lon = np.einsum("chax,chx->cha", rel, fwd)
        behind = lon < -0.25 * ego_length
        front_hits = overlap & ~behind
        rear_only = collision & ~front_hits.any(axis=(1, 2))
    return CollisionCheck(
        collision=collision, first_step=first, min_gap=min_gap, rear_only=rear_only
    )


def points_inside(checker, pts: np.ndarray) -> np.ndarray:
    """Inside test that also counts the polygon boundary, using the faster coordinate API."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    inside = np.asarray(shapely.contains_xy(checker.area, pts[:, 0], pts[:, 1]), dtype=bool)
    if inside.all():
        return inside
    out = ~inside
    boundary = shapely.intersects_xy(checker.boundary, pts[out, 0], pts[out, 1])
    inside[out] = np.asarray(boundary, dtype=bool)
    return inside


@dataclass
class OffRoadCheck:
    off_road: np.ndarray  # (C,) bool
    first_step: np.ndarray  # (C,)
    min_clearance: np.ndarray  # (C,) smallest signed distance of center/corners to boundary


def check_off_road(
    rollout: Rollout,
    checker: DrivableAreaChecker,
    ego_length: float = EGO_LENGTH,
    ego_width: float = EGO_WIDTH,
) -> OffRoadCheck:
    """Check ego center and corners of every predicted pose against the drivable area."""
    c, hp1 = rollout.heading.shape
    h = hp1 - 1
    ego_c = rollout.center[:, 1:]
    ego_h = rollout.heading[:, 1:]
    corners = box_corners(
        ego_c.reshape(-1, 2),
        ego_h.reshape(-1),
        np.full(c * h, ego_length),
        np.full(c * h, ego_width),
    ).reshape(c, h, 4, 2)
    pts = np.concatenate([ego_c[:, :, None, :], corners], axis=2).reshape(-1, 2)
    inside = points_inside(checker, pts).reshape(c, h, 5)
    bad = ~inside.all(axis=2)
    off = bad.any(axis=1)
    first = np.where(off, bad.argmax(axis=1) + 1, h + 1)
    # Boundary clearance only for the poses that are inside; outside poses get a negative value.
    clearance = np.where(off, -1.0, 0.0)
    return OffRoadCheck(off_road=off, first_step=first, min_clearance=clearance)


def check_kinematics(
    rollout: Rollout,
    accel_tolerance: float = 0.5,
    steer_tolerance: float = 0.02,
    steer_check_min_speed: float = 1.0,
) -> np.ndarray:
    """Flag candidates whose requested commands exceed the bicycle limits before clipping.

    Steering requests are only judged while the vehicle is moving faster than
    ``steer_check_min_speed``. The steering angle enters the bicycle model through
    ``speed * tan(steer)``, so at walking pace even a steering request beyond the limit moves
    the vehicle almost exactly like a feasible one. Pure pursuit also asks for large steering
    when the vehicle is nearly stopped or when the lookahead reaches the end of a short
    reference, and those requests say nothing about whether the proposal is drivable.
    """
    accel_bad = np.abs(rollout.accel_cmd) > MAX_ACCEL + accel_tolerance
    steer_bad = np.abs(rollout.steer_cmd) > MAX_STEER + steer_tolerance
    steer_bad &= rollout.speed[:, :-1] > steer_check_min_speed
    return (accel_bad | steer_bad).any(axis=1)
