from __future__ import annotations

import math

import numpy as np
import pytest
from shapely.geometry import Polygon

from conftest import REAL_SAMPLE
from shield_plan.data import find_scenario_dirs, load_scenario
from shield_plan.sim.geometry import (
    EGO_LENGTH,
    EGO_WIDTH,
    Box,
    DrivableAreaChecker,
    ReferencePath,
    box_corners,
    boxes_overlap_scalar,
    build_route_centerline,
    signed_box_distance,
)


def _corners(box: Box) -> np.ndarray:
    return box.corners()


def test_sat_overlap_and_separation_axis_aligned():
    a = Box(0.0, 0.0, 0.0, 4.0, 2.0)
    assert boxes_overlap_scalar(a, Box(3.0, 0.0, 0.0, 4.0, 2.0))
    assert boxes_overlap_scalar(a, Box(4.0, 0.0, 0.0, 4.0, 2.0))  # touching
    b = Box(5.0, 0.0, 0.0, 4.0, 2.0)
    assert not boxes_overlap_scalar(a, b)
    _, sd = signed_box_distance(_corners(a), [0.0], _corners(b), [0.0])
    assert sd[0] == pytest.approx(1.0)
    # Lateral separation only.
    c = Box(0.0, 3.0, 0.0, 4.0, 2.0)
    _, sd = signed_box_distance(_corners(a), [0.0], _corners(c), [0.0])
    assert sd[0] == pytest.approx(1.0)


def test_sat_rotated_edge_cases():
    a = Box(0.0, 0.0, 0.0, 4.0, 2.0)
    # A thin box rotated 45 degrees near a corner: separating axis is a diagonal.
    b = Box(2.9, 1.9, math.pi / 4, 2.0, 0.2)
    pa, pb = a.polygon(), b.polygon()
    assert boxes_overlap_scalar(a, b) == pa.intersects(pb)
    c = Box(3.2, 2.2, math.pi / 4, 2.0, 0.2)
    assert boxes_overlap_scalar(a, c) == a.polygon().intersects(c.polygon())
    # Perpendicular boxes forming a cross overlap.
    d = Box(0.0, 0.0, math.pi / 2, 4.0, 1.0)
    assert boxes_overlap_scalar(a, d)
    # Perpendicular box just beyond the front bumper.
    e = Box(2.6, 0.0, math.pi / 2, 4.0, 1.0)
    assert not boxes_overlap_scalar(a, e)
    _, sd = signed_box_distance(_corners(a), [0.0], _corners(e), [math.pi / 2])
    assert sd[0] == pytest.approx(0.1)


def test_penetration_depth_is_negative():
    a = Box(0.0, 0.0, 0.0, 4.0, 2.0)
    b = Box(3.5, 0.0, 0.0, 4.0, 2.0)
    overlap, sd = signed_box_distance(_corners(a), [0.0], _corners(b), [0.0])
    assert overlap[0]
    assert sd[0] == pytest.approx(-0.5)


def test_vectorized_matches_scalar_and_shapely():
    rng = np.random.default_rng(7)
    n = 400
    ego = Box(0.0, 0.0, 0.3, EGO_LENGTH, EGO_WIDTH)
    centers = rng.uniform(-7, 7, (n, 2))
    headings = rng.uniform(-math.pi, math.pi, n)
    lengths = rng.uniform(0.7, 12.0, n)
    widths = rng.uniform(0.7, 2.6, n)
    other = box_corners(centers, headings, lengths, widths)
    overlap, signed = signed_box_distance(ego.corners(), [ego.heading], other, headings)
    ego_poly = ego.polygon()
    for i in range(n):
        scalar = boxes_overlap_scalar(ego, Box(*centers[i], headings[i], lengths[i], widths[i]))
        assert bool(overlap[i]) == scalar
        poly = Polygon(other[i])
        if ego_poly.distance(poly) > 1e-9:
            assert bool(overlap[i]) == ego_poly.intersects(poly)
        if not ego_poly.intersects(poly):
            assert signed[i] == pytest.approx(ego_poly.distance(poly), abs=1e-9)
        else:
            assert signed[i] <= 1e-9


def test_drivable_area_tolerance(synthetic_root):
    scenario = load_scenario(synthetic_root / "synthetic-0001")
    checker = DrivableAreaChecker(scenario.map)
    # Road spans y in [-6, 6]; buffered by 0.25 m gives |y| <= 6.25.
    assert checker.contains_point(10.0, 0.0)
    off, dist, sd = checker.ego_query(np.array([10.0, 0.0]), 0.0)
    assert not off and dist == 0.0
    assert np.all(sd > 0)
    # Ego half width is about 0.98 m, so center at y = 5.2 keeps corners inside 6.25.
    off, _, _ = checker.ego_query(np.array([10.0, 5.2]), 0.0)
    assert not off
    # Center at y = 5.4 puts the left corners beyond 6.25 but within 6.5.
    off, dist, _ = checker.ego_query(np.array([10.0, 5.4]), 0.0)
    assert off and dist > 0.0
    # Center itself outside.
    off, dist, _ = checker.ego_query(np.array([10.0, 6.5]), 0.0)
    assert off
    assert checker.signed_distance(np.array([[10.0, 7.25]]))[0] == pytest.approx(-1.0, abs=1e-6)
    assert checker.signed_distance(np.array([[10.0, 5.25]]))[0] == pytest.approx(1.0, abs=1e-6)


def test_frenet_roundtrip_straight_and_curved():
    straight = ReferencePath(np.column_stack([np.linspace(0, 50, 11), np.zeros(11)]))
    s, d, _ = straight.project(np.array([12.3, 1.5]))
    assert s == pytest.approx(12.3)
    assert d == pytest.approx(1.5)  # left of +x is +y
    s, d, _ = straight.project(np.array([12.3, -2.0]))
    assert d == pytest.approx(-2.0)
    # Extrapolation beyond both ends.
    s, d, _ = straight.project(np.array([55.0, 1.0]))
    assert s == pytest.approx(55.0)
    s, _, _ = straight.project(np.array([-3.0, 0.0]))
    assert s == pytest.approx(-3.0)

    theta = np.linspace(0.0, math.pi / 2, 200)
    arc = np.column_stack([40.0 * np.cos(theta), 40.0 * np.sin(theta)])
    path = ReferencePath(arc)
    rng = np.random.default_rng(3)
    for _ in range(200):
        s0 = rng.uniform(1.0, path.length - 1.0)
        d0 = rng.uniform(-1.5, 1.5)
        p = path.to_cartesian(s0, d0)
        s1, d1, _ = path.project(p)
        assert s1 == pytest.approx(s0, abs=3e-2)
        assert d1 == pytest.approx(d0, abs=1e-3)
        q = path.to_cartesian(s1, d1)
        assert np.linalg.norm(q - p) < 1e-2
    assert path.curvature_at(path.length / 2) == pytest.approx(1 / 40.0, rel=1e-2)


def test_reference_path_drops_duplicates_and_heading():
    pts = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 1.0]])
    path = ReferencePath(pts)
    assert len(path.points) == 3
    assert path.length == pytest.approx(2.0)
    assert path.heading_at(0.5) == pytest.approx(0.0)
    assert path.heading_at(1.5) == pytest.approx(math.pi / 2)
    with pytest.raises(ValueError):
        ReferencePath(np.array([[0.0, 0.0], [0.0, 0.0]]))


def test_route_centerline_on_synthetic(synthetic_root):
    scenario = load_scenario(synthetic_root / "synthetic-0001")
    ref, source = build_route_centerline(scenario.map, scenario.ego.xy, scenario.ego.heading)
    assert source in ("lane_graph", "logged_path")
    s, d, _ = ref.project(scenario.ego.xy[49])
    assert abs(d) < 0.5


@pytest.mark.real_data
@pytest.mark.skipif(not REAL_SAMPLE.is_dir(), reason="AV2 sample not downloaded")
def test_real_map_drivable_and_route():
    dirs = find_scenario_dirs(REAL_SAMPLE)
    assert len(dirs) == 40
    for d in dirs:
        scenario = load_scenario(d)
        checker = DrivableAreaChecker(scenario.map)
        ego = scenario.ego
        # The logged AV footprint stays on the road for the whole log.
        for t in range(0, 110, 5):
            off, _, _ = checker.ego_query(ego.xy[t], float(ego.heading[t]))
            assert not off, (scenario.scenario_id, t)
        ref, source = build_route_centerline(scenario.map, ego.xy, ego.heading)
        assert source in ("lane_graph", "logged_path")
        _, dlat = ref.project_many(ego.xy[49:])
        assert np.mean(np.abs(dlat)) < 3.0
