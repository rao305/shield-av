from __future__ import annotations

import math

import numpy as np
import pytest

from shield_plan.sim.kinematics import (
    DT,
    MAX_ACCEL,
    MAX_SPEED,
    MAX_STEER,
    MAX_STEER_RATE,
    REAR_TO_CENTER,
    WHEELBASE,
    BicycleState,
    TrajectoryTracker,
    center_to_rear,
    initial_state_from_log,
    rear_to_center,
    step,
    wrap_angle,
)


def test_straight_line_integration():
    s = BicycleState(0.0, 0.0, 0.0, 5.0, 0.0)
    for _ in range(10):
        s, _ = step(s, 0.0, 0.0)
    assert s.x == pytest.approx(5.0)
    assert s.y == pytest.approx(0.0, abs=1e-12)
    assert s.heading == pytest.approx(0.0)
    assert s.speed == pytest.approx(5.0)


def test_constant_steering_traces_circle():
    delta = 0.3
    radius = WHEELBASE / math.tan(delta)
    speed = 4.0
    s = BicycleState(0.0, 0.0, 0.0, speed, delta)
    omega = speed * math.tan(delta) / WHEELBASE
    for k in range(1, 40):
        s, applied = step(s, 0.0, delta)
        assert applied[1] == pytest.approx(delta)
        theta = omega * DT * k
        # Forward Euler moves along the chord; the rear axle stays close to the circle
        # centered at (0, radius) and the heading matches the analytic yaw exactly.
        assert s.heading == pytest.approx(float(wrap_angle(theta)), abs=1e-9)
        # Forward Euler steps along chords, so the rear axle settles onto a slightly larger
        # circle whose chord subtends the same angle; check that radius instead.
        chord_radius = speed * DT / (2.0 * math.sin(omega * DT / 2.0))
        dist = math.hypot(
            s.x - chord_radius * math.sin(omega * DT / 2.0),
            s.y - chord_radius * math.cos(omega * DT / 2.0),
        )
        assert dist == pytest.approx(chord_radius, rel=1e-9)
        assert dist == pytest.approx(radius, rel=2e-2)


def test_circle_radius_matches_small_step_limit():
    delta = -0.4
    radius = WHEELBASE / math.tan(abs(delta))
    s = BicycleState(0.0, 0.0, 0.0, 3.0, delta)
    pts = []
    for _ in range(30):
        s, _ = step(s, 0.0, delta, dt=0.001)
        pts.append((s.x, s.y))
    pts = np.array(pts)
    # Fit a circle through the rear-axle path.
    a = np.column_stack([2 * pts, np.ones(len(pts))])
    b = np.sum(pts**2, axis=1)
    cx, cy, c = np.linalg.lstsq(a, b, rcond=None)[0]
    fit_r = math.sqrt(c + cx**2 + cy**2)
    assert fit_r == pytest.approx(radius, rel=1e-3)
    assert cy < 0  # negative steering turns right


def test_zero_speed_stays_stationary_without_yaw_drift():
    s = BicycleState(1.0, 2.0, 0.7, 0.0, 0.0)
    for _ in range(20):
        s, _ = step(s, 0.0, MAX_STEER)
        assert (s.x, s.y) == (1.0, 2.0)
        assert s.heading == pytest.approx(0.7)
        assert s.speed == 0.0
    # Braking cannot push the speed below zero (no reverse).
    s = BicycleState(0.0, 0.0, 0.0, 0.2, 0.0)
    s, _ = step(s, -MAX_ACCEL, 0.0)
    assert s.speed == 0.0
    x_stop = s.x
    s, _ = step(s, -MAX_ACCEL, 0.0)
    assert s.x == x_stop
    assert s.speed == 0.0


def test_accel_and_speed_limits():
    s = BicycleState(0.0, 0.0, 0.0, 1.0, 0.0)
    s, applied = step(s, 100.0, 0.0)
    assert applied[0] == MAX_ACCEL
    assert s.speed == pytest.approx(1.0 + MAX_ACCEL * DT)
    s, applied = step(s, -100.0, 0.0)
    assert applied[0] == -MAX_ACCEL
    s = BicycleState(0.0, 0.0, 0.0, MAX_SPEED - 0.1, 0.0)
    s, _ = step(s, MAX_ACCEL, 0.0)
    assert s.speed == MAX_SPEED


def test_steering_magnitude_and_rate_limits():
    s = BicycleState(0.0, 0.0, 0.0, 5.0, 0.0)
    prev = s.steering
    for _ in range(20):
        s, applied = step(s, 0.0, 5.0)
        assert abs(s.steering - prev) <= MAX_STEER_RATE * DT + 1e-12
        assert abs(s.steering) <= MAX_STEER + 1e-12
        prev = s.steering
    assert s.steering == pytest.approx(MAX_STEER)
    s, _ = step(s, 0.0, -5.0)
    assert s.steering == pytest.approx(MAX_STEER - MAX_STEER_RATE * DT)


def test_center_rear_conversion_roundtrip():
    rx, ry = center_to_rear(10.0, 5.0, 0.3)
    cx, cy = rear_to_center(rx, ry, 0.3)
    assert (cx, cy) == pytest.approx((10.0, 5.0))
    assert math.hypot(10.0 - rx, 5.0 - ry) == pytest.approx(REAR_TO_CENTER)


def test_initial_state_from_log():
    t = np.arange(110)
    xy = np.column_stack([t * 1.0, np.zeros_like(t, dtype=float)])
    heading = np.zeros(110)
    vel = np.column_stack([np.full(110, 10.0), np.zeros(110)])
    s = initial_state_from_log(xy, heading, vel)
    assert s.speed == pytest.approx(10.0)
    assert s.steering == pytest.approx(0.0)
    assert s.x == pytest.approx(49.0 - REAR_TO_CENTER)
    # Constant yaw rate of 0.2 rad/s at 10 m/s.
    heading = 0.02 * t
    vel_turn = 10.0 * np.column_stack([np.cos(heading), np.sin(heading)])
    s = initial_state_from_log(xy, heading, vel_turn)
    assert s.steering == pytest.approx(math.atan(0.2 * WHEELBASE / 10.0), rel=1e-6)
    # Stationary: steering estimate is zero.
    s = initial_state_from_log(xy, heading, vel * 0.0)
    assert s.steering == 0.0
    assert s.speed == 0.0


def _rollout_tracker(traj: np.ndarray, state: BicycleState, steps: int):
    tracker = TrajectoryTracker()
    centers = [np.array(state.center)]
    for k in range(steps):
        a, d = tracker.control(state, traj[k:], 0)
        state, _ = step(state, a, d)
        centers.append(np.array(state.center))
    return np.array(centers), state


def test_tracker_follows_straight_trajectory():
    state = BicycleState(-REAR_TO_CENTER, 0.5, 0.0, 8.0, 0.0)
    ts = np.arange(1, 61) * DT
    traj = np.column_stack([8.0 * ts, np.zeros_like(ts), np.zeros_like(ts)])
    centers, _ = _rollout_tracker(traj, state, 60)
    err = np.abs(centers[1:, 1])
    assert err.max() < 0.6
    assert abs(centers[-1, 0] - traj[-1, 0]) < 1.0


def test_tracker_follows_curved_trajectory():
    radius = 30.0
    speed = 6.0
    omega = speed / radius
    ts = np.arange(0, 61) * DT
    pts = np.column_stack([radius * np.sin(omega * ts), radius * (1 - np.cos(omega * ts))])
    headings = omega * ts
    state = BicycleState(*center_to_rear(0.0, 0.0, 0.0), 0.0, speed, 0.0)
    traj = np.column_stack([pts[1:], headings[1:]])
    centers, _ = _rollout_tracker(traj, state, 60)
    err = np.linalg.norm(centers[1:] - pts[1:], axis=1)
    assert err.mean() < 0.3
    assert err.max() < 0.8


def test_tracker_stops_for_stationary_plan():
    state = BicycleState(-REAR_TO_CENTER, 0.0, 0.0, 0.0, 0.0)
    traj = np.zeros((60, 3))
    centers, end = _rollout_tracker(traj, state, 60)
    assert np.linalg.norm(centers[-1]) < 1e-9
    assert end.speed == 0.0


def test_tracker_slows_down_to_stop_at_end_of_plan():
    state = BicycleState(-REAR_TO_CENTER, 0.0, 0.0, 3.0, 0.0)
    xs = np.minimum(np.arange(1, 61) * DT * 3.0, 6.0)
    traj = np.column_stack([xs, np.zeros_like(xs), np.zeros_like(xs)])
    centers, end = _rollout_tracker(traj, state, 60)
    assert end.speed < 0.3
    assert centers[-1, 0] < 7.0
