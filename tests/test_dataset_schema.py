from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import Point

from conftest import REAL_SAMPLE, write_synthetic_scenario
from shield_plan.data import (
    ScenarioFormatError,
    build_splits,
    check_disjoint,
    find_scenario_dirs,
    load_scenario,
    rank_scenarios,
    validate_scenario,
)
from shield_plan.data.validate import estimate_ego_speed_from_positions


def test_load_synthetic_scenario(synthetic_root: Path):
    dirs = find_scenario_dirs(synthetic_root)
    assert [d.name for d in dirs] == ["synthetic-0001"]
    sc = load_scenario(dirs[0])
    assert sc.scenario_id == "synthetic-0001"
    assert sc.city == "pittsburgh"
    assert sc.num_timesteps == 110
    assert set(sc.tracks) == {"AV", "lead", "ped", "partial"}
    assert sc.focal_track_id == "lead"
    assert sc.ego.is_ego
    assert len(sc.agents()) == 3


def test_dense_arrays_and_partial_tracks(synthetic_root: Path):
    sc = load_scenario(synthetic_root / "synthetic-0001")
    ego = sc.ego
    assert ego.xy.shape == (110, 2)
    assert ego.present.all()
    assert np.allclose(ego.xy[:, 0], np.arange(110) * 1.0)
    assert np.allclose(ego.speed, 10.0)

    partial = sc.tracks["partial"]
    assert partial.first_timestep() == 10
    assert partial.last_timestep() == 80
    assert partial.present.sum() == 71
    assert np.isnan(partial.xy[9]).all()
    assert np.isfinite(partial.xy[10]).all()


def test_map_geometry(synthetic_root: Path):
    sc = load_scenario(synthetic_root / "synthetic-0001")
    m = sc.map
    assert set(m.lane_segments) == {1}
    lane = m.lane_segments[1]
    assert lane.centerline.shape[1] == 2
    assert np.allclose(lane.left_boundary[:, 1], 3.0)
    assert np.allclose(lane.right_boundary[:, 1], -3.0)
    assert lane.successors == [2]
    assert len(m.drivable_areas) == 1
    assert len(m.pedestrian_crossings) == 1

    drivable = m.drivable_union()
    assert drivable.covers(Point(50.0, 0.0))
    assert not drivable.covers(Point(50.0, 7.0))
    assert m.pedestrian_crossings[0].polygon().area == pytest.approx(48.0)


def test_heading_is_radians_ccw(synthetic_root: Path):
    sc = load_scenario(synthetic_root / "synthetic-0001")
    assert np.allclose(sc.tracks["ped"].heading, math.pi / 2)


def test_validate_clean_scenario(synthetic_root: Path):
    sc = load_scenario(synthetic_root / "synthetic-0001")
    assert validate_scenario(sc) == []
    assert np.allclose(estimate_ego_speed_from_positions(sc), 10.0)


def test_validate_flags_ego_leaving_road(synthetic_root: Path):
    sc = load_scenario(synthetic_root / "synthetic-0001")
    sc.ego.xy[60, 1] = 9.0
    problems = validate_scenario(sc)
    assert any("outside drivable area" in p for p in problems)


def test_missing_av_step_is_rejected(tmp_path: Path):
    sdir = write_synthetic_scenario(tmp_path, "missing-av", drop_av_step=5)
    with pytest.raises(ScenarioFormatError, match="AV"):
        load_scenario(sdir)


def test_short_scenario_is_rejected(tmp_path: Path):
    sdir = write_synthetic_scenario(tmp_path, "short", num_timesteps=50)
    with pytest.raises(ScenarioFormatError, match="110"):
        load_scenario(sdir)
    sc = load_scenario(sdir, require_full_length=False)
    assert sc.num_timesteps == 50


def test_missing_map_raises(tmp_path: Path):
    sdir = write_synthetic_scenario(tmp_path, "no-map", include_map=False)
    with pytest.raises(FileNotFoundError):
        load_scenario(sdir)


def test_splits_are_deterministic_and_disjoint():
    ids = [f"scenario-{i:05d}" for i in range(500)]
    sizes = {"train": 200, "dev": 50, "test": 100}
    a = build_splits(ids, sizes, seed=2026)
    b = build_splits(list(reversed(ids)), sizes, seed=2026)
    assert a == b
    assert {k: len(v) for k, v in a.items()} == sizes
    check_disjoint(a)
    c = build_splits(ids, sizes, seed=7)
    assert a["train"] != c["train"]


def test_split_prefix_stability():
    ids = [f"scenario-{i:05d}" for i in range(300)]
    small = build_splits(ids, {"train": 50})
    large = build_splits(ids, {"train": 120})
    assert set(small["train"]) <= set(large["train"])
    assert rank_scenarios(ids)[:50] != sorted(ids)[:50]


def test_split_too_many_requested():
    with pytest.raises(ValueError):
        build_splits(["a", "b"], {"train": 3})


def test_check_disjoint_detects_overlap():
    with pytest.raises(ValueError, match="both"):
        check_disjoint({"train": ["a", "b"], "test": ["b"]})


real_data = pytest.mark.skipif(
    not REAL_SAMPLE.is_dir(), reason="local Argoverse 2 sample not downloaded"
)


def _real_dirs() -> list[Path]:
    return find_scenario_dirs(REAL_SAMPLE)


@real_data
@pytest.mark.real_data
def test_real_sample_schema_and_geometry():
    dirs = _real_dirs()
    assert len(dirs) >= 3
    for d in dirs:
        sc = load_scenario(d)
        assert sc.scenario_id == d.name
        assert sc.num_timesteps == 110
        assert sc.ego.present.all()
        assert sc.focal_track_id != "AV"
        assert len(sc.map.lane_segments) > 0
        assert len(sc.map.drivable_areas) > 0
        assert validate_scenario(sc) == [], (d.name, validate_scenario(sc))


@real_data
@pytest.mark.real_data
def test_real_logged_velocity_matches_positions():
    for d in _real_dirs()[:5]:
        sc = load_scenario(d)
        est = estimate_ego_speed_from_positions(sc)
        logged = sc.ego.speed
        # Ignore the one-sided endpoints of the finite difference.
        assert np.median(np.abs(est[1:-1] - logged[1:-1])) < 0.5


@real_data
@pytest.mark.real_data
def test_real_sample_split_determinism():
    ids = [d.name for d in _real_dirs()]
    a = build_splits(ids, {"dev": 5, "test": 10})
    b = build_splits(ids[::-1], {"dev": 5, "test": 10})
    assert a == b
    check_disjoint(a)
