from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd
import pytest

REAL_SAMPLE = Path(__file__).resolve().parents[1] / "data" / "av2_sample" / "val"


def write_synthetic_scenario(
    root: Path,
    scenario_id: str = "synthetic-0001",
    num_timesteps: int = 110,
    drop_av_step: int | None = None,
    include_map: bool = True,
) -> Path:
    """Write a small straight-road scenario in the Argoverse 2 file layout.

    The AV drives along +x at 10 m/s on a road spanning y in [-6, 6]. A lead vehicle drives
    ahead of it, a pedestrian crosses, and a second vehicle is only tracked for part of the log.
    """
    sdir = root / scenario_id
    sdir.mkdir(parents=True, exist_ok=True)
    rows = []

    def add(track_id, object_type, category, t, x, y, heading, vx, vy):
        rows.append(
            {
                "observed": True,
                "track_id": track_id,
                "object_type": object_type,
                "object_category": category,
                "timestep": t,
                "position_x": float(x),
                "position_y": float(y),
                "heading": float(heading),
                "velocity_x": float(vx),
                "velocity_y": float(vy),
                "scenario_id": scenario_id,
                "start_timestamp": 0.0,
                "end_timestamp": 10.9e9,
                "num_timestamps": num_timesteps,
                "focal_track_id": "lead",
                "city": "pittsburgh",
            }
        )

    for t in range(num_timesteps):
        if t == drop_av_step:
            continue
        time = 0.1 * t
        add("AV", "vehicle", 1, t, 10.0 * time, 0.0, 0.0, 10.0, 0.0)
        add("lead", "vehicle", 3, t, 30.0 + 8.0 * time, 0.0, 0.0, 8.0, 0.0)
        add("ped", "pedestrian", 0, t, 60.0, -5.0 + 1.0 * time, math.pi / 2, 0.0, 1.0)
        if 10 <= t <= 80:
            add("partial", "vehicle", 0, t, 5.0, 3.5, 0.0, 0.0, 0.0)
    pd.DataFrame(rows).to_parquet(sdir / f"scenario_{scenario_id}.parquet", index=False)

    if include_map:
        xs = [float(x) for x in range(-20, 161, 10)]
        lane = {
            "id": 1,
            "lane_type": "VEHICLE",
            "is_intersection": False,
            "centerline": [{"x": x, "y": 0.0, "z": 0.0} for x in xs],
            "left_lane_boundary": [{"x": x, "y": 3.0, "z": 0.0} for x in xs],
            "right_lane_boundary": [{"x": x, "y": -3.0, "z": 0.0} for x in xs],
            "predecessors": [],
            "successors": [2],
            "left_neighbor_id": None,
            "right_neighbor_id": None,
        }
        road = {
            "id": 10,
            "area_boundary": [
                {"x": -20.0, "y": -6.0, "z": 0.0},
                {"x": 160.0, "y": -6.0, "z": 0.0},
                {"x": 160.0, "y": 6.0, "z": 0.0},
                {"x": -20.0, "y": 6.0, "z": 0.0},
                {"x": -20.0, "y": -6.0, "z": 0.0},
            ],
        }
        crossing = {
            "id": 20,
            "edge1": [{"x": 58.0, "y": -6.0, "z": 0.0}, {"x": 58.0, "y": 6.0, "z": 0.0}],
            "edge2": [{"x": 62.0, "y": -6.0, "z": 0.0}, {"x": 62.0, "y": 6.0, "z": 0.0}],
        }
        raw = {
            "drivable_areas": {"10": road},
            "lane_segments": {"1": lane},
            "pedestrian_crossings": {"20": crossing},
        }
        with open(sdir / f"log_map_archive_{scenario_id}.json", "w") as f:
            json.dump(raw, f)
    return sdir


@pytest.fixture
def synthetic_root(tmp_path: Path) -> Path:
    write_synthetic_scenario(tmp_path)
    return tmp_path
