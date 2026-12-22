"""Loader for Argoverse 2 motion forecasting scenarios (parquet tracks + map JSON)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from shield_plan.data.schema import (
    EGO_TRACK_ID,
    NUM_TIMESTEPS,
    AgentTrack,
    DrivableArea,
    LaneSegment,
    PedestrianCrossing,
    Scenario,
    ScenarioMap,
)

REQUIRED_COLUMNS = frozenset(
    {
        "observed",
        "track_id",
        "object_type",
        "object_category",
        "timestep",
        "position_x",
        "position_y",
        "heading",
        "velocity_x",
        "velocity_y",
        "scenario_id",
        "num_timestamps",
        "focal_track_id",
        "city",
    }
)


class ScenarioFormatError(ValueError):
    """Raised when a scenario file does not match the expected Argoverse 2 layout."""


def _xy(points: list[dict]) -> np.ndarray:
    return np.array([[p["x"], p["y"]] for p in points], dtype=np.float64).reshape(-1, 2)


def find_scenario_dirs(root: str | Path) -> list[Path]:
    """Return scenario directories under ``root`` (``<root>/<scenario_id>/``), sorted by id."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"scenario root not found: {root}")
    dirs = [
        p for p in root.iterdir() if p.is_dir() and (p / f"scenario_{p.name}.parquet").is_file()
    ]
    return sorted(dirs, key=lambda p: p.name)


def load_map(path: str | Path) -> ScenarioMap:
    with open(path) as f:
        raw = json.load(f)
    for key in ("lane_segments", "drivable_areas"):
        if key not in raw:
            raise ScenarioFormatError(f"{path}: missing '{key}'")

    lanes: dict[int, LaneSegment] = {}
    for key, seg in raw["lane_segments"].items():
        lane_id = int(seg.get("id", key))
        lanes[lane_id] = LaneSegment(
            lane_id=lane_id,
            lane_type=str(seg.get("lane_type", "VEHICLE")),
            is_intersection=bool(seg.get("is_intersection", False)),
            centerline=_xy(seg["centerline"]),
            left_boundary=_xy(seg["left_lane_boundary"]),
            right_boundary=_xy(seg["right_lane_boundary"]),
            predecessors=[int(p) for p in seg.get("predecessors", [])],
            successors=[int(s) for s in seg.get("successors", [])],
            left_neighbor_id=seg.get("left_neighbor_id"),
            right_neighbor_id=seg.get("right_neighbor_id"),
        )

    areas_raw = raw["drivable_areas"]
    areas_iter = areas_raw.values() if isinstance(areas_raw, dict) else areas_raw
    areas = [
        DrivableArea(area_id=int(a["id"]), boundary=_xy(a["area_boundary"])) for a in areas_iter
    ]

    crossings_raw = raw.get("pedestrian_crossings", {})
    crossings_iter = crossings_raw.values() if isinstance(crossings_raw, dict) else crossings_raw
    crossings = [
        PedestrianCrossing(crossing_id=int(c["id"]), edge1=_xy(c["edge1"]), edge2=_xy(c["edge2"]))
        for c in crossings_iter
    ]
    return ScenarioMap(lane_segments=lanes, drivable_areas=areas, pedestrian_crossings=crossings)


def _build_track(track_id: str, rows: pd.DataFrame, num_timesteps: int) -> AgentTrack:
    rows = rows.sort_values("timestep")
    ts = rows["timestep"].to_numpy(dtype=np.int64)
    if ts.min() < 0 or ts.max() >= num_timesteps:
        raise ScenarioFormatError(f"track {track_id}: timestep out of range")
    xy = np.full((num_timesteps, 2), np.nan)
    heading = np.full(num_timesteps, np.nan)
    velocity = np.full((num_timesteps, 2), np.nan)
    observed = np.zeros(num_timesteps, dtype=bool)
    present = np.zeros(num_timesteps, dtype=bool)
    xy[ts, 0] = rows["position_x"].to_numpy(dtype=np.float64)
    xy[ts, 1] = rows["position_y"].to_numpy(dtype=np.float64)
    heading[ts] = rows["heading"].to_numpy(dtype=np.float64)
    velocity[ts, 0] = rows["velocity_x"].to_numpy(dtype=np.float64)
    velocity[ts, 1] = rows["velocity_y"].to_numpy(dtype=np.float64)
    observed[ts] = rows["observed"].to_numpy(dtype=bool)
    present[ts] = True
    return AgentTrack(
        track_id=track_id,
        object_type=str(rows["object_type"].iloc[0]),
        object_category=int(rows["object_category"].iloc[0]),
        xy=xy,
        heading=heading,
        velocity=velocity,
        observed=observed,
        present=present,
    )


def load_scenario(scenario_dir: str | Path, require_full_length: bool = True) -> Scenario:
    """Load one ``<root>/<scenario_id>`` directory into a :class:`Scenario`."""
    scenario_dir = Path(scenario_dir)
    sid = scenario_dir.name
    parquet_path = scenario_dir / f"scenario_{sid}.parquet"
    map_path = scenario_dir / f"log_map_archive_{sid}.json"
    if not parquet_path.is_file():
        raise FileNotFoundError(parquet_path)
    if not map_path.is_file():
        raise FileNotFoundError(map_path)

    df = pd.read_parquet(parquet_path)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ScenarioFormatError(f"{parquet_path}: missing columns {sorted(missing)}")
    num_timesteps = int(df["num_timestamps"].iloc[0])
    if require_full_length and num_timesteps != NUM_TIMESTEPS:
        raise ScenarioFormatError(
            f"{parquet_path}: expected {NUM_TIMESTEPS} timestamps, got {num_timesteps}"
        )

    tracks = {
        str(tid): _build_track(str(tid), rows, num_timesteps)
        for tid, rows in df.groupby("track_id", sort=True)
    }
    if EGO_TRACK_ID not in tracks:
        raise ScenarioFormatError(f"{parquet_path}: no '{EGO_TRACK_ID}' track")
    if not tracks[EGO_TRACK_ID].present.all():
        raise ScenarioFormatError(
            f"{parquet_path}: '{EGO_TRACK_ID}' track is not present at every timestep"
        )

    return Scenario(
        scenario_id=str(df["scenario_id"].iloc[0]),
        city=str(df["city"].iloc[0]),
        focal_track_id=str(df["focal_track_id"].iloc[0]),
        tracks=tracks,
        map=load_map(map_path),
        num_timesteps=num_timesteps,
    )
