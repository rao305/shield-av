"""Tests for route construction, including the stationary-AV fallback."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from shield_plan.planners.route import ROUTE_EXTENSION_M, build_route
from test_safety_shield import _scenario, _straight_track


def _stationary_scenario(heading: float):
    ego = _straight_track("AV", "vehicle", 5.0, 1.0, 0.0)
    ego = replace(
        ego,
        xy=np.tile([5.0, 1.0], (len(ego.xy), 1)),
        heading=np.full(len(ego.heading), heading),
        velocity=np.zeros_like(ego.velocity),
    )
    scenario = _scenario([ego], "stationary")
    # Drop the lane graph so the route falls back to the logged AV path, a single point.
    return replace(scenario, map=replace(scenario.map, lane_segments={}))


def test_stationary_av_without_lane_route_uses_heading():
    heading = 0.7
    route, label = build_route(_stationary_scenario(heading))
    assert label == "stationary_heading"
    assert route.length > ROUTE_EXTENSION_M
    direction = np.array([math.cos(heading), math.sin(heading)])
    s, d = route.project(np.array([5.0, 1.0]))
    assert abs(d) < 1e-6
    ahead = route.position(np.array([s + 30.0]))[0]
    np.testing.assert_allclose(ahead, np.array([5.0, 1.0]) + 30.0 * direction, atol=1e-6)
    assert np.all(np.isfinite(route.heading_at(np.linspace(0.0, route.length, 20))))


def test_moving_av_route_is_unchanged():
    scenario = _scenario([_straight_track("AV", "vehicle", 0.0, 0.0, 10.0)], "moving")
    route, label = build_route(scenario)
    assert label != "stationary_heading"
    _, d = route.project(np.array([50.0, 0.0]))
    assert abs(d) < 0.5
