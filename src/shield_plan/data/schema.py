"""Data structures shared by the scenario loaders and the closed-loop simulator."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union

NUM_TIMESTEPS = 110
DT = 0.1
EGO_TRACK_ID = "AV"

# Argoverse 2 motion forecasting track categories.
CATEGORY_FRAGMENT = 0
CATEGORY_UNSCORED = 1
CATEGORY_SCORED = 2
CATEGORY_FOCAL = 3

# Agents that occupy space and can collide with the ego vehicle. "background" tracks are
# static map furniture from the autolabeler and are not treated as obstacles.
COLLISION_OBJECT_TYPES = frozenset(
    {
        "vehicle",
        "bus",
        "pedestrian",
        "cyclist",
        "motorcyclist",
        "riderless_bicycle",
        "static",
        "construction",
        "unknown",
    }
)


@dataclass
class AgentTrack:
    """One tracked object in a scenario, stored as dense arrays indexed by timestep.

    Missing observations are stored as NaN in the float arrays and False in ``present``.
    """

    track_id: str
    object_type: str
    object_category: int
    xy: np.ndarray  # (T, 2) city frame, metres
    heading: np.ndarray  # (T,) radians, CCW from +x
    velocity: np.ndarray  # (T, 2) m/s, city frame
    observed: np.ndarray  # (T,) bool, detection (True) vs interpolation (False)
    present: np.ndarray  # (T,) bool

    @property
    def is_ego(self) -> bool:
        return self.track_id == EGO_TRACK_ID

    @property
    def speed(self) -> np.ndarray:
        return np.hypot(self.velocity[:, 0], self.velocity[:, 1])

    def first_timestep(self) -> int:
        idx = np.flatnonzero(self.present)
        if idx.size == 0:
            raise ValueError(f"track {self.track_id} has no observations")
        return int(idx[0])

    def last_timestep(self) -> int:
        idx = np.flatnonzero(self.present)
        if idx.size == 0:
            raise ValueError(f"track {self.track_id} has no observations")
        return int(idx[-1])


@dataclass
class LaneSegment:
    lane_id: int
    lane_type: str
    is_intersection: bool
    centerline: np.ndarray  # (N, 2)
    left_boundary: np.ndarray  # (N, 2)
    right_boundary: np.ndarray  # (N, 2)
    predecessors: list[int] = field(default_factory=list)
    successors: list[int] = field(default_factory=list)
    left_neighbor_id: int | None = None
    right_neighbor_id: int | None = None


@dataclass
class DrivableArea:
    area_id: int
    boundary: np.ndarray  # (N, 2)

    def polygon(self) -> Polygon:
        poly = Polygon(self.boundary)
        if not poly.is_valid:
            poly = poly.buffer(0)
        return poly


@dataclass
class PedestrianCrossing:
    crossing_id: int
    edge1: np.ndarray
    edge2: np.ndarray

    def polygon(self) -> Polygon:
        return Polygon(np.vstack([self.edge1, self.edge2[::-1]]))


@dataclass
class ScenarioMap:
    lane_segments: dict[int, LaneSegment]
    drivable_areas: list[DrivableArea]
    pedestrian_crossings: list[PedestrianCrossing]

    def drivable_union(self):
        """Union of all drivable-area polygons as a (Multi)Polygon."""
        return unary_union([area.polygon() for area in self.drivable_areas])


@dataclass
class Scenario:
    scenario_id: str
    city: str
    focal_track_id: str
    tracks: dict[str, AgentTrack]
    map: ScenarioMap
    num_timesteps: int = NUM_TIMESTEPS

    @property
    def ego(self) -> AgentTrack:
        return self.tracks[EGO_TRACK_ID]

    def agents(self) -> list[AgentTrack]:
        return [t for tid, t in self.tracks.items() if tid != EGO_TRACK_ID]
