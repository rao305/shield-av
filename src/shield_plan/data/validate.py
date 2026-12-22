"""Schema and geometry checks for loaded scenarios (used by gate G0)."""

from __future__ import annotations

import numpy as np
from shapely.geometry import Point

from shield_plan.data.schema import DT, EGO_TRACK_ID, NUM_TIMESTEPS, Scenario


def validate_scenario(scenario: Scenario, offroad_tolerance_m: float = 0.25) -> list[str]:
    """Return a list of problems found in ``scenario``; an empty list means it passed."""
    problems: list[str] = []
    if scenario.num_timesteps != NUM_TIMESTEPS:
        problems.append(f"num_timesteps={scenario.num_timesteps}, expected {NUM_TIMESTEPS}")

    ego = scenario.tracks.get(EGO_TRACK_ID)
    if ego is None:
        problems.append("missing AV track")
        return problems
    if not ego.present.all():
        problems.append("AV track has missing timesteps")
    if ego.object_type != "vehicle":
        problems.append(f"AV object_type is {ego.object_type!r}")

    for tid, track in scenario.tracks.items():
        idx = track.present
        for name, arr in (
            ("xy", track.xy),
            ("heading", track.heading),
            ("velocity", track.velocity),
        ):
            if not np.isfinite(arr[idx]).all():
                problems.append(f"track {tid}: non-finite {name}")
        steps = np.flatnonzero(idx)
        if steps.size and steps[-1] - steps[0] + 1 != steps.size:
            problems.append(f"track {tid}: timestep gap")
        if np.abs(track.heading[idx]).max(initial=0.0) > np.pi + 1e-6:
            problems.append(f"track {tid}: heading outside [-pi, pi]")

    if not scenario.map.drivable_areas:
        problems.append("no drivable areas")
    if not scenario.map.lane_segments:
        problems.append("no lane segments")
    for lane in scenario.map.lane_segments.values():
        if len(lane.centerline) < 2:
            problems.append(f"lane {lane.lane_id}: centerline has fewer than 2 points")
    for area in scenario.map.drivable_areas:
        if len(area.boundary) < 3:
            problems.append(f"drivable area {area.area_id}: fewer than 3 boundary points")

    if scenario.map.drivable_areas and ego.present.all():
        drivable = scenario.map.drivable_union().buffer(offroad_tolerance_m)
        outside = sum(not drivable.covers(Point(x, y)) for x, y in ego.xy)
        if outside:
            problems.append(f"AV center outside drivable area at {outside} timesteps")
    return problems


def estimate_ego_speed_from_positions(scenario: Scenario) -> np.ndarray:
    """Central-difference speed of the AV from positions, for checking logged velocities."""
    xy = scenario.ego.xy
    vel = np.gradient(xy, DT, axis=0)
    return np.hypot(vel[:, 0], vel[:, 1])
