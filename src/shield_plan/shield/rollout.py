"""Batched bicycle-model rollouts of candidate trajectories and control sequences."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from shield_plan.sim.kinematics import (
    DT,
    MAX_ACCEL,
    MAX_SPEED,
    MAX_STEER,
    MAX_STEER_RATE,
    REAR_TO_CENTER,
    WHEELBASE,
    BicycleState,
    headings_from_points,
    wrap_angle,
)

# TrajectoryTracker defaults (protocol simulator).
LOOKAHEAD_MIN = 3.0
LOOKAHEAD_GAIN = 0.3
POSITION_GAIN = 0.3


@dataclass
class Rollout:
    """Predicted ego motion for C candidates over H steps.

    Index 0 along the time axis is the current state; indices 1..H are predicted states.
    """

    center: np.ndarray  # (C, H + 1, 2) box centers
    heading: np.ndarray  # (C, H + 1)
    speed: np.ndarray  # (C, H + 1)
    steering: np.ndarray  # (C, H + 1)
    accel_cmd: np.ndarray  # (C, H) requested acceleration before clipping
    steer_cmd: np.ndarray  # (C, H) requested steering before clipping


def _prepare_reference(trajectory: np.ndarray, fallback_heading: float):
    traj = np.asarray(trajectory, dtype=np.float64)
    if traj.ndim == 1:
        traj = traj.reshape(1, -1)
    centers = traj[:, :2]
    if traj.shape[1] >= 3 and np.all(np.isfinite(traj[:, 2])):
        headings = traj[:, 2]
    else:
        headings = headings_from_points(centers, fallback_heading)
    offset = REAR_TO_CENTER * np.stack([np.cos(headings), np.sin(headings)], axis=1)
    rear = centers - offset
    speeds = traj[:, 3] if traj.shape[1] >= 4 else None
    seg = np.linalg.norm(np.diff(rear, axis=0), axis=1) if len(rear) > 1 else np.zeros(0)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    return centers, rear, speeds, seg, cum


def rollout_trajectory(
    state: BicycleState, trajectory: np.ndarray, horizon: int, dt: float = DT
) -> Rollout:
    """Roll one planned trajectory through the simulator tracker and bicycle model.

    Reproduces ``TrajectoryTracker.control`` followed by ``step`` for ``horizon`` steps, with
    the trajectory indexed from the first upcoming step. The loop uses Python floats and
    ``math`` functions, which is much faster than NumPy scalars for a single trajectory.
    """
    horizon = int(horizon)
    out = _alloc(1, horizon, state)
    traj = np.asarray(trajectory, dtype=np.float64)
    if traj.ndim == 1:
        traj = traj.reshape(1, -1)
    if traj.shape[0] == 0 or traj.shape[1] < 2:
        return rollout_controls(
            state, np.zeros((1, horizon)), np.full((1, horizon), state.steering)
        )
    centers, rear, speeds, seg, _ = _prepare_reference(traj, state.heading)
    n = len(centers)
    cx_l = centers[:, 0].tolist()
    cy_l = centers[:, 1].tolist()
    rx = rear[:, 0].tolist()
    ry = rear[:, 1].tolist()
    seg_l = seg.tolist()
    sp_l = speeds.tolist() if speeds is not None else None
    path_len = float(seg.sum())

    x, y, h, v, delta = state.x, state.y, state.heading, state.speed, state.steering
    acc_out = out.accel_cmd[0]
    steer_out = out.steer_cmd[0]
    cen = out.center[0]
    for k in range(horizon):
        cos_h = math.cos(h)
        sin_h = math.sin(h)
        cx = x + REAR_TO_CENTER * cos_h
        cy = y + REAR_TO_CENTER * sin_h
        kk = k if k < n else n - 1
        if sp_l is not None and math.isfinite(sp_l[kk]):
            v_ref = sp_l[kk]
        elif kk + 1 < n:
            v_ref = math.hypot(cx_l[kk + 1] - cx_l[kk], cy_l[kk + 1] - cy_l[kk]) / dt
        else:
            v_ref = ((cx_l[kk] - cx) * cos_h + (cy_l[kk] - cy) * sin_h) / dt
        lon_err = (cx_l[kk] - (cx + v * dt * cos_h)) * cos_h + (
            cy_l[kk] - (cy + v * dt * sin_h)
        ) * sin_h
        accel = (v_ref - v) / dt + POSITION_GAIN * lon_err / (dt * dt)

        lookahead = max(LOOKAHEAD_MIN, LOOKAHEAD_GAIN * v)
        j = kk
        dist = math.hypot(rx[j] - x, ry[j] - y)
        while j + 1 < n and dist < lookahead:
            dist += seg_l[j]
            j += 1
        dx = rx[j] - x
        dy = ry[j] - y
        target_dist = math.hypot(dx, dy)
        stationary = path_len < 0.3 and math.hypot(cx_l[0] - cx, cy_l[0] - cy) < 0.3
        if stationary:
            accel, steer = -v / dt, 0.0
        elif target_dist < 1e-3:
            steer = 0.0
        else:
            alpha = float(wrap_angle(math.atan2(dy, dx) - h))
            if abs(alpha) > math.pi / 2 and v < 0.5:
                steer = 0.0
            else:
                steer = math.atan2(2.0 * WHEELBASE * math.sin(alpha), target_dist)
        acc_out[k] = accel
        steer_out[k] = steer

        a = min(max(accel, -MAX_ACCEL), MAX_ACCEL)
        cmd = min(max(steer, -MAX_STEER), MAX_STEER)
        max_change = MAX_STEER_RATE * dt
        delta = delta + min(max(cmd - delta, -max_change), max_change)
        delta = min(max(delta, -MAX_STEER), MAX_STEER)
        x = x + v * cos_h * dt
        y = y + v * sin_h * dt
        h = float(wrap_angle(h + v * math.tan(delta) / WHEELBASE * dt))
        v = min(max(v + a * dt, 0.0), MAX_SPEED)
        cen[k + 1, 0] = x + REAR_TO_CENTER * math.cos(h)
        cen[k + 1, 1] = y + REAR_TO_CENTER * math.sin(h)
        out.heading[0, k + 1] = h
        out.speed[0, k + 1] = v
        out.steering[0, k + 1] = delta
    return out


def rollout_controls(
    state: BicycleState, accel: np.ndarray, steer: np.ndarray, dt: float = DT
) -> Rollout:
    """Roll C control sequences ``accel, steer`` of shape (C, H) from the current state."""
    accel = np.atleast_2d(np.asarray(accel, dtype=np.float64))
    steer = np.atleast_2d(np.asarray(steer, dtype=np.float64))
    c, horizon = accel.shape
    out = _alloc(c, horizon, state)
    x = np.full(c, state.x)
    y = np.full(c, state.y)
    h = np.full(c, state.heading)
    v = np.full(c, state.speed)
    delta = np.full(c, state.steering)
    for k in range(horizon):
        a = accel[:, k]
        s = steer[:, k]
        out.accel_cmd[:, k] = a
        out.steer_cmd[:, k] = s
        x, y, h, v, delta = _bicycle_step(x, y, h, v, delta, a, s, dt)
        out.center[:, k + 1, 0] = x + REAR_TO_CENTER * np.cos(h)
        out.center[:, k + 1, 1] = y + REAR_TO_CENTER * np.sin(h)
        out.heading[:, k + 1] = h
        out.speed[:, k + 1] = v
        out.steering[:, k + 1] = delta
    return out


def _bicycle_step(x, y, h, v, delta, accel, steer, dt):
    a = np.minimum(np.maximum(accel, -MAX_ACCEL), MAX_ACCEL)
    cmd = np.minimum(np.maximum(steer, -MAX_STEER), MAX_STEER)
    max_change = MAX_STEER_RATE * dt
    delta = delta + np.minimum(np.maximum(cmd - delta, -max_change), max_change)
    delta = np.minimum(np.maximum(delta, -MAX_STEER), MAX_STEER)
    x = x + v * np.cos(h) * dt
    y = y + v * np.sin(h) * dt
    h = wrap_angle(h + v * np.tan(delta) / WHEELBASE * dt)
    v = np.minimum(np.maximum(v + a * dt, 0.0), MAX_SPEED)
    return x, y, h, v, delta


def _alloc(c: int, horizon: int, state: BicycleState) -> Rollout:
    out = Rollout(
        center=np.zeros((c, horizon + 1, 2)),
        heading=np.zeros((c, horizon + 1)),
        speed=np.zeros((c, horizon + 1)),
        steering=np.zeros((c, horizon + 1)),
        accel_cmd=np.zeros((c, horizon)),
        steer_cmd=np.zeros((c, horizon)),
    )
    cx, cy = state.center
    out.center[:, 0] = (cx, cy)
    out.heading[:, 0] = state.heading
    out.speed[:, 0] = state.speed
    out.steering[:, 0] = state.steering
    return out


def _store(out: Rollout, c: int, k: int, x, y, h, v, delta) -> None:
    out.center[c, k] = (x + REAR_TO_CENTER * np.cos(h), y + REAR_TO_CENTER * np.sin(h))
    out.heading[c, k] = h
    out.speed[c, k] = v
    out.steering[c, k] = delta


def rollout_reference_batch(
    state: BicycleState,
    centers: np.ndarray,
    headings: np.ndarray,
    speeds: np.ndarray | None,
    dt: float = DT,
) -> Rollout:
    """Batched version of :func:`rollout_trajectory` for C references of shape (C, H, ...).

    ``centers`` is (C, H, 2), ``headings`` is (C, H), and ``speeds`` is (C, H) or None.
    """
    centers = np.asarray(centers, dtype=np.float64)
    headings = np.asarray(headings, dtype=np.float64)
    c, n = centers.shape[:2]
    horizon = n
    offset = REAR_TO_CENTER * np.stack([np.cos(headings), np.sin(headings)], axis=-1)
    rear = centers - offset
    seg = np.linalg.norm(np.diff(rear, axis=1), axis=2) if n > 1 else np.zeros((c, 0))
    path_len = seg.sum(axis=1)
    out = _alloc(c, horizon, state)

    x = np.full(c, state.x)
    y = np.full(c, state.y)
    h = np.full(c, state.heading)
    v = np.full(c, state.speed)
    delta = np.full(c, state.steering)
    idx = np.arange(c)
    for k in range(horizon):
        cx = x + REAR_TO_CENTER * np.cos(h)
        cy = y + REAR_TO_CENTER * np.sin(h)
        fx, fy = np.cos(h), np.sin(h)
        if speeds is not None:
            v_ref = speeds[:, k]
        elif k + 1 < n:
            v_ref = np.linalg.norm(centers[:, k + 1] - centers[:, k], axis=1) / dt
        else:
            v_ref = ((centers[:, k, 0] - cx) * fx + (centers[:, k, 1] - cy) * fy) / dt
        lon_err = (centers[:, k, 0] - (cx + v * dt * fx)) * fx + (
            centers[:, k, 1] - (cy + v * dt * fy)
        ) * fy
        accel = (v_ref - v) / dt + POSITION_GAIN * lon_err / (dt * dt)

        lookahead = np.maximum(LOOKAHEAD_MIN, LOOKAHEAD_GAIN * v)
        j = np.full(c, k)
        dist = np.hypot(rear[idx, j, 0] - x, rear[idx, j, 1] - y)
        for _ in range(n - k):
            adv = (j + 1 < n) & (dist < lookahead)
            if not np.any(adv):
                break
            dist = np.where(adv, dist + seg[idx, np.minimum(j, max(n - 2, 0))], dist)
            j = np.where(adv, j + 1, j)
        dx = rear[idx, j, 0] - x
        dy = rear[idx, j, 1] - y
        target_dist = np.hypot(dx, dy)
        stationary = (path_len < 0.3) & (
            np.hypot(centers[:, 0, 0] - cx, centers[:, 0, 1] - cy) < 0.3
        )
        alpha = wrap_angle(np.arctan2(dy, dx) - h)
        steer = np.arctan2(2.0 * WHEELBASE * np.sin(alpha), np.maximum(target_dist, 1e-9))
        steer = np.where((np.abs(alpha) > np.pi / 2) & (v < 0.5), 0.0, steer)
        steer = np.where(target_dist < 1e-3, 0.0, steer)
        accel = np.where(stationary, -v / dt, accel)
        steer = np.where(stationary, 0.0, steer)
        out.accel_cmd[:, k] = accel
        out.steer_cmd[:, k] = steer
        x, y, h, v, delta = _bicycle_step(x, y, h, v, delta, accel, steer, dt)
        out.center[:, k + 1, 0] = x + REAR_TO_CENTER * np.cos(h)
        out.center[:, k + 1, 1] = y + REAR_TO_CENTER * np.sin(h)
        out.heading[:, k + 1] = h
        out.speed[:, k + 1] = v
        out.steering[:, k + 1] = delta
    return out


def track_reference_batch(
    state: BicycleState,
    centers: np.ndarray,
    speeds: np.ndarray,
    heading_gain: float = 1.0,
    lateral_gain: float = 1.5,
    dt: float = DT,
) -> Rollout:
    """Follow time-indexed reference trajectories with a batched Stanley-style controller.

    ``centers`` is (C, H, 2) and ``speeds`` is (C, H). At step k the controller aims at
    reference row k, one step ahead, using the reference heading from the segment that ends
    at that row. The returned rollout stores the requested commands, so the executed motion
    can be replayed by commanding them directly.
    """
    centers = np.asarray(centers, dtype=np.float64)
    speeds = np.asarray(speeds, dtype=np.float64)
    c, n = centers.shape[:2]
    out = _alloc(c, n, state)
    x = np.full(c, state.x)
    y = np.full(c, state.y)
    h = np.full(c, state.heading)
    v = np.full(c, state.speed)
    delta = np.full(c, state.steering)
    prev = np.repeat(np.array([[state.center[0], state.center[1]]]), c, axis=0)
    for k in range(n):
        target = centers[:, k]
        seg = target - prev
        seg_len = np.hypot(seg[:, 0], seg[:, 1])
        ref_h = np.where(seg_len > 0.02, np.arctan2(seg[:, 1], seg[:, 0]), h)
        cx = x + REAR_TO_CENTER * np.cos(h)
        cy = y + REAR_TO_CENTER * np.sin(h)
        fx, fy = np.cos(h), np.sin(h)
        v_ref = speeds[:, k]
        lon_err = (target[:, 0] - (cx + v * dt * fx)) * fx + (
            target[:, 1] - (cy + v * dt * fy)
        ) * fy
        accel = (v_ref - v) / dt + POSITION_GAIN * lon_err / (dt * dt)
        # Cross-track error at the front axle relative to the reference heading.
        fxl = x + WHEELBASE * np.cos(h)
        fyl = y + WHEELBASE * np.sin(h)
        ex = fxl - target[:, 0]
        ey = fyl - target[:, 1]
        cross = -np.sin(ref_h) * ex + np.cos(ref_h) * ey
        heading_err = wrap_angle(ref_h - h)
        steer = heading_gain * heading_err + np.arctan2(-lateral_gain * cross, v + 1.0)
        # A stopped reference holds the vehicle in place.
        stopped = (v_ref < 0.05) & (v < 0.3) & (seg_len < 0.05)
        accel = np.where(stopped, -v / dt, accel)
        steer = np.where(stopped, 0.0, steer)
        out.accel_cmd[:, k] = accel
        out.steer_cmd[:, k] = steer
        x, y, h, v, delta = _bicycle_step(x, y, h, v, delta, accel, steer, dt)
        out.center[:, k + 1, 0] = x + REAR_TO_CENTER * np.cos(h)
        out.center[:, k + 1, 1] = y + REAR_TO_CENTER * np.sin(h)
        out.heading[:, k + 1] = h
        out.speed[:, k + 1] = v
        out.steering[:, k + 1] = delta
        prev = target
    return out
