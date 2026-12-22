"""Kinematic bicycle model and a trajectory-tracking controller for the ego vehicle.

The model follows section 3 of ``docs/protocol.md``. The state is the rear-axle pose
``(x, y, heading, speed)`` plus the steering angle, the control is ``(accel, steer)`` where
``steer`` is the commanded steering angle, and integration is forward Euler at 10 Hz.
Logged and planned positions are box centers, so helpers convert between the rear axle and
the box center with the fixed rear-axle-to-center offset.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

DT = 0.1
WHEELBASE = 2.85
REAR_TO_CENTER = 1.422
MAX_ACCEL = 4.0
MAX_STEER = 0.6
MAX_STEER_RATE = 0.6
MAX_SPEED = 25.0

HISTORY_END = 49


def wrap_angle(angle: float | np.ndarray) -> float | np.ndarray:
    """Wrap angle(s) to [-pi, pi)."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


@dataclass(frozen=True)
class BicycleState:
    """Ego state at the rear axle."""

    x: float
    y: float
    heading: float
    speed: float
    steering: float = 0.0

    @property
    def center(self) -> tuple[float, float]:
        return rear_to_center(self.x, self.y, self.heading)

    def as_array(self) -> np.ndarray:
        return np.array([self.x, self.y, self.heading, self.speed, self.steering])


def rear_to_center(x: float, y: float, heading: float) -> tuple[float, float]:
    return (
        x + REAR_TO_CENTER * math.cos(heading),
        y + REAR_TO_CENTER * math.sin(heading),
    )


def center_to_rear(x: float, y: float, heading: float) -> tuple[float, float]:
    return (
        x - REAR_TO_CENTER * math.cos(heading),
        y - REAR_TO_CENTER * math.sin(heading),
    )


def centers_to_rear(centers: np.ndarray, headings: np.ndarray) -> np.ndarray:
    centers = np.asarray(centers, dtype=np.float64).reshape(-1, 2)
    headings = np.asarray(headings, dtype=np.float64).reshape(-1)
    offset = REAR_TO_CENTER * np.stack([np.cos(headings), np.sin(headings)], axis=1)
    return centers - offset


def clip_control(accel: float, steer: float) -> tuple[float, float]:
    """Clip a command to the acceleration and steering limits."""
    return (
        float(np.clip(accel, -MAX_ACCEL, MAX_ACCEL)),
        float(np.clip(steer, -MAX_STEER, MAX_STEER)),
    )


def step(
    state: BicycleState, accel: float, steer: float, dt: float = DT
) -> tuple[BicycleState, tuple[float, float]]:
    """Advance the bicycle model by one step.

    The commanded steering is clipped to ``|steer| <= 0.6`` and rate limited to
    ``0.6 rad/s`` relative to the current steering angle. The resulting steering angle is
    held over the step (forward Euler), then the acceleration is applied and the speed is
    clipped to ``[0, 25]`` so the vehicle never reverses.

    Returns the next state and the control actually applied ``(accel, steering)``.
    """
    accel, steer_cmd = clip_control(accel, steer)
    max_change = MAX_STEER_RATE * dt
    steering = state.steering + float(np.clip(steer_cmd - state.steering, -max_change, max_change))
    steering = float(np.clip(steering, -MAX_STEER, MAX_STEER))

    x = state.x + state.speed * math.cos(state.heading) * dt
    y = state.y + state.speed * math.sin(state.heading) * dt
    heading = state.heading + state.speed * math.tan(steering) / WHEELBASE * dt
    heading = float(wrap_angle(heading))
    speed = float(np.clip(state.speed + accel * dt, 0.0, MAX_SPEED))
    return BicycleState(x, y, heading, speed, steering), (accel, steering)


def initial_state_from_log(
    xy: np.ndarray, heading: np.ndarray, velocity: np.ndarray, t: int = HISTORY_END
) -> BicycleState:
    """Rear-axle state at timestep ``t`` from logged AV center poses and velocities.

    The initial steering angle is estimated from the heading change over ``t-2..t``:
    ``delta = atan(yaw_rate * L / v)``. At very low speed the estimate is unreliable and
    the steering is set to zero.
    """
    h = float(heading[t])
    rx, ry = center_to_rear(float(xy[t, 0]), float(xy[t, 1]), h)
    speed = float(velocity[t, 0] * math.cos(h) + velocity[t, 1] * math.sin(h))
    speed = float(np.clip(speed, 0.0, MAX_SPEED))
    steering = 0.0
    if speed > 0.5 and t >= 2:
        yaw_rate = float(wrap_angle(heading[t] - heading[t - 2])) / (2.0 * DT)
        steering = float(np.clip(math.atan(yaw_rate * WHEELBASE / speed), -MAX_STEER, MAX_STEER))
    return BicycleState(rx, ry, float(wrap_angle(h)), speed, steering)


def headings_from_points(points: np.ndarray, fallback: float) -> np.ndarray:
    """Tangent headings along a polyline of waypoints, holding the last valid heading."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    n = len(pts)
    out = np.full(n, fallback, dtype=np.float64)
    if n < 2:
        return out
    diffs = np.diff(pts, axis=0)
    seg_len = np.hypot(diffs[:, 0], diffs[:, 1])
    seg_head = np.arctan2(diffs[:, 1], diffs[:, 0])
    last = fallback
    for i in range(n):
        j = min(i, n - 2)
        # Use the outgoing segment when it has length, otherwise the previous valid heading.
        if seg_len[j] > 1e-3:
            last = float(seg_head[j])
        elif i > 0 and seg_len[i - 1] > 1e-3:
            last = float(seg_head[i - 1])
        out[i] = last
    return out


@dataclass
class TrajectoryTracker:
    """Track a time-indexed 10 Hz waypoint trajectory with the bicycle model.

    Lateral control is pure pursuit on the rear-axle reference: the planned centers are
    shifted back by the rear-axle-to-center offset along the trajectory heading, and the
    lookahead point is the first reference point at least ``max(lookahead_min,
    lookahead_gain * speed)`` metres ahead of the rear axle. Longitudinal control follows
    the reference speed implied by the spacing of consecutive waypoints.

    Waypoints are box centers in the city frame. Each row is ``(x, y)`` or
    ``(x, y, heading)`` or ``(x, y, heading, speed)``. Row ``i`` is the target for the
    ``i + 1``-th step after the plan was made.
    """

    lookahead_min: float = 3.0
    lookahead_gain: float = 0.3
    speed_gain: float = 1.0
    position_gain: float = 0.3

    def control(
        self,
        state: BicycleState,
        trajectory: np.ndarray,
        step_index: int = 0,
    ) -> tuple[float, float]:
        traj = np.asarray(trajectory, dtype=np.float64)
        if traj.ndim == 1:
            traj = traj.reshape(1, -1)
        if traj.shape[0] == 0 or traj.shape[1] < 2:
            return 0.0, 0.0
        centers = traj[:, :2]
        n = len(centers)
        if traj.shape[1] >= 3 and np.all(np.isfinite(traj[:, 2])):
            headings = traj[:, 2]
        else:
            headings = headings_from_points(centers, state.heading)
        rear_ref = centers_to_rear(centers, headings)

        k = int(np.clip(step_index, 0, n - 1))
        cx, cy = state.center
        center_now = np.array([cx, cy])

        # Longitudinal control. The speed reached at the end of this step sets the distance
        # covered during the following step, so the controller acts one step ahead: it aims
        # for the reference speed implied by the waypoint spacing and corrects the position
        # error predicted for the next step with a small gain.
        fwd = np.array([math.cos(state.heading), math.sin(state.heading)])
        if traj.shape[1] >= 4 and np.isfinite(traj[k, 3]):
            v_ref = float(traj[k, 3])
        elif k + 1 < n:
            v_ref = float(np.linalg.norm(centers[k + 1] - centers[k])) / DT
        else:
            v_ref = float((centers[k] - center_now) @ fwd) / DT
        predicted_next = center_now + state.speed * DT * fwd
        lon_err = float((centers[k] - predicted_next) @ fwd)
        accel = (v_ref - state.speed) / DT + self.position_gain * lon_err / (DT * DT)

        # Pure pursuit toward a lookahead point on the rear-axle reference.
        rear_now = np.array([state.x, state.y])
        lookahead = max(self.lookahead_min, self.lookahead_gain * state.speed)
        j = k
        dist = float(np.linalg.norm(rear_ref[j] - rear_now))
        while j + 1 < n and dist < lookahead:
            dist += float(np.linalg.norm(rear_ref[j + 1] - rear_ref[j]))
            j += 1
        target = rear_ref[j]
        delta_xy = target - rear_now
        target_dist = float(np.linalg.norm(delta_xy))

        path_len = float(np.sum(np.linalg.norm(np.diff(centers, axis=0), axis=1))) if n > 1 else 0.0
        stationary_plan = path_len < 0.3 and float(np.linalg.norm(centers[0] - center_now)) < 0.3
        if stationary_plan:
            return -state.speed / DT, 0.0
        if target_dist < 1e-3:
            return accel, 0.0
        alpha = float(wrap_angle(math.atan2(delta_xy[1], delta_xy[0]) - state.heading))
        if abs(alpha) > math.pi / 2 and state.speed < 0.5:
            # Target behind a nearly stopped vehicle: do not spin in place.
            steer = 0.0
        else:
            steer = math.atan2(2.0 * WHEELBASE * math.sin(alpha), target_dist)
        return float(accel), float(steer)
