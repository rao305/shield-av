"""Traffic agents: log replay and reactive IDM followers."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from shield_plan.data.schema import COLLISION_OBJECT_TYPES, Scenario
from shield_plan.sim.geometry import EGO_LENGTH, ReferencePath, object_size
from shield_plan.sim.kinematics import DT, wrap_angle

FOLLOWER_TYPES = frozenset({"vehicle", "bus"})
FOLLOWER_PATH_DISTANCE = 2.0
FOLLOWER_HEADING_TOLERANCE = math.radians(30.0)

IDM_TIME_HEADWAY = 1.5
IDM_MIN_GAP = 2.0
IDM_MAX_ACCEL = 1.5
IDM_COMFORT_DECEL = 2.0
IDM_EXPONENT = 4.0
IDM_MIN_GAP_FLOOR = 0.1
IDM_MAX_DECEL = 8.0
LEADER_LATERAL_RANGE = 4.0


@dataclass
class AgentState:
    track_id: str
    object_type: str
    x: float
    y: float
    heading: float
    vx: float
    vy: float
    length: float
    width: float
    reactive: bool = False


class _Follower:
    """A logged vehicle that follows the ego, driven by IDM along its logged path."""

    def __init__(self, track, length: float, width: float):
        self.track = track
        self.length = length
        self.width = width
        idx = np.flatnonzero(track.present)
        pts = track.xy[idx]
        self.path = ReferencePath(pts) if len(np.unique(pts, axis=0)) >= 2 else None
        self.s = 0.0
        self.speed = 0.0
        speeds = track.speed[idx]
        self.desired_speed = float(np.nanmax(speeds)) if speeds.size else 0.0

    def reset(self, t0: int) -> None:
        if self.path is not None:
            self.s, _, _ = self.path.project(self.track.xy[t0])
        h = self.track.heading[t0]
        v = self.track.velocity[t0]
        proj = v[0] * math.cos(h) + v[1] * math.sin(h)
        self.speed = float(max(0.0, proj if np.isfinite(proj) else 0.0))

    def advance(self, ego_center: np.ndarray, ego_speed: float, ego_heading: float) -> None:
        if self.path is None or self.desired_speed <= 1e-3:
            return
        v = self.speed
        s_ego, d_ego, i = self.path.project(ego_center)
        interaction = 0.0
        if s_ego > self.s and abs(d_ego) <= LEADER_LATERAL_RANGE:
            gap = s_ego - self.s - 0.5 * (self.length + EGO_LENGTH)
            gap = max(gap, IDM_MIN_GAP_FLOOR)
            tangent = self.path.seg_heading[i]
            v_lead = ego_speed * math.cos(ego_heading - tangent)
            dv = v - v_lead
            s_star = IDM_MIN_GAP + max(
                0.0,
                v * IDM_TIME_HEADWAY
                + v * dv / (2.0 * math.sqrt(IDM_MAX_ACCEL * IDM_COMFORT_DECEL)),
            )
            interaction = (s_star / gap) ** 2
        free = (v / self.desired_speed) ** IDM_EXPONENT
        accel = IDM_MAX_ACCEL * (1.0 - free - interaction)
        accel = max(accel, -IDM_MAX_DECEL)
        self.speed = max(0.0, v + accel * DT)
        self.s = min(self.s + self.speed * DT, self.path.length)

    def state_at(self, t: int) -> tuple[np.ndarray, float, float]:
        if self.path is None:
            return self.track.xy[t], float(self.track.heading[t]), 0.0
        s = float(np.clip(self.s, 0.0, self.path.length))
        return self.path.position_at(s), self.path.heading_at(s), self.speed


def _distinct(pts: np.ndarray) -> np.ndarray:
    if len(pts) < 2:
        return pts
    keep = np.ones(len(pts), dtype=bool)
    keep[1:] = np.linalg.norm(np.diff(pts, axis=0), axis=1) > 1e-6
    return pts[keep]


def select_followers(scenario: Scenario, t0: int = 49) -> list[str]:
    """Vehicles that follow the ego at the start of the rollout (protocol section 3).

    A vehicle or bus present at ``t0`` qualifies when it is behind the ego along the ego
    heading, its heading is within 30 degrees of the ego heading, and its logged path from
    ``t0`` onward passes within 2.0 m of the ego's logged path from ``t0`` onward.
    """
    ego = scenario.ego
    ego_xy = ego.xy[t0]
    ego_h = float(ego.heading[t0])
    fwd = np.array([math.cos(ego_h), math.sin(ego_h)])
    ego_future = ego.xy[t0:]
    ego_future = ego_future[np.all(np.isfinite(ego_future), axis=1)]
    ego_ref = ReferencePath(ego_future) if len(_distinct(ego_future)) >= 2 else None
    followers = []
    for track in scenario.agents():
        if track.object_type not in FOLLOWER_TYPES or not track.present[t0]:
            continue
        rel = track.xy[t0] - ego_xy
        if float(rel @ fwd) >= 0.0:
            continue
        dh = abs(float(wrap_angle(track.heading[t0] - ego_h)))
        if dh > FOLLOWER_HEADING_TOLERANCE:
            continue
        pts = track.xy[t0:]
        pts = pts[np.all(np.isfinite(pts), axis=1)]
        if len(pts) == 0 or len(ego_future) == 0:
            continue
        best = math.inf
        if ego_ref is not None:
            for p in pts:
                s, d, _ = ego_ref.project(p)
                if -1e-6 <= s <= ego_ref.length + 1e-6:
                    best = min(best, abs(d))
        best = min(
            best, float(np.linalg.norm(pts[:, None, :] - ego_future[None, :, :], axis=2).min())
        )
        if best <= FOLLOWER_PATH_DISTANCE:
            followers.append(track.track_id)
    return followers


class TrafficSimulator:
    """Provides agent states at each timestep in log-replay or reactive mode."""

    def __init__(self, scenario: Scenario, mode: str = "log_replay", t0: int = 49):
        if mode not in ("log_replay", "reactive"):
            raise ValueError(f"unknown traffic mode: {mode}")
        self.scenario = scenario
        self.mode = mode
        self.t0 = t0
        self.followers: dict[str, _Follower] = {}
        if mode == "reactive":
            for tid in select_followers(scenario, t0):
                track = scenario.tracks[tid]
                length, width = object_size(track.object_type)
                self.followers[tid] = _Follower(track, length, width)
        self.reset()

    @property
    def follower_ids(self) -> list[str]:
        return sorted(self.followers)

    def reset(self) -> None:
        for f in self.followers.values():
            f.reset(self.t0)

    def advance(self, ego_center: np.ndarray, ego_speed: float, ego_heading: float) -> None:
        """Advance reactive followers one step, given the ego state after that step."""
        for f in self.followers.values():
            f.advance(ego_center, ego_speed, ego_heading)

    def agents_at(self, t: int) -> list[AgentState]:
        out: list[AgentState] = []
        for tid, track in self.scenario.tracks.items():
            if track.is_ego or track.object_type not in COLLISION_OBJECT_TYPES:
                continue
            if t >= len(track.present) or not track.present[t]:
                continue
            length, width = object_size(track.object_type)
            follower = self.followers.get(tid)
            if follower is not None and t > self.t0:
                xy, heading, speed = follower.state_at(t)
                vx, vy = speed * math.cos(heading), speed * math.sin(heading)
                reactive = True
            else:
                xy = track.xy[t]
                heading = float(track.heading[t])
                vx, vy = float(track.velocity[t, 0]), float(track.velocity[t, 1])
                reactive = follower is not None
            out.append(
                AgentState(
                    track_id=tid,
                    object_type=track.object_type,
                    x=float(xy[0]),
                    y=float(xy[1]),
                    heading=heading,
                    vx=vx,
                    vy=vy,
                    length=length,
                    width=width,
                    reactive=reactive,
                )
            )
        return out
