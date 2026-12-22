"""Rule-based lane-following planner with IDM car-following in the Frenet frame."""

from __future__ import annotations

import math

import numpy as np

from shield_plan.data.schema import Scenario
from shield_plan.planners.route import RouteCenterline, build_route
from shield_plan.sim.engine import ROLLOUT_START, Observation, PlanResult
from shield_plan.sim.geometry import EGO_LENGTH, EGO_WIDTH
from shield_plan.sim.kinematics import DT, MAX_ACCEL, MAX_SPEED, wrap_angle

HORIZON_STEPS = 30

IDM_MAX_ACCEL = 1.5
IDM_COMFORT_DECEL = 2.0
IDM_TIME_HEADWAY = 1.2
IDM_MIN_GAP = 2.5
IDM_EXPONENT = 4.0
IDM_GAP_FLOOR = 0.3
IDM_MAX_DECEL = 4.0

CORRIDOR_MARGIN = 0.3
LAT_BLEND_MIN_M = 8.0
LAT_BLEND_TIME_S = 1.5
CURVATURE_LAT_ACCEL = 2.0
CURVATURE_LOOKAHEAD_BASE_M = 10.0
CURVATURE_LOOKAHEAD_TIME_S = 2.0
TARGET_SPEED_CAP = 20.0
STOPPED_SPEED = 0.5
RECENT_WINDOW = 20


class RuleBasedPlanner:
    """Follow the route centerline with curvature-limited speed and IDM car-following.

    The route is the lane-graph centerline chained along the logged AV path (protocol
    section 5). The desired speed is the ego speed at the end of the history. A vehicle that
    is stopped at the handover keeps its pace from the last two seconds if it was moving
    then, and otherwise stays stopped. The nearest agent ahead whose box overlaps the ego
    corridor is the IDM leader. The longitudinal profile is rolled out for 3.0 s at 10 Hz,
    and the lateral offset decays smoothly toward the centerline. Output rows are
    ``(x, y, heading, speed)`` box-center waypoints.
    """

    def __init__(self, horizon_steps: int = HORIZON_STEPS, target_speed: float | None = None):
        self.horizon_steps = horizon_steps
        self.fixed_target_speed = target_speed
        self.route: RouteCenterline | None = None
        self.route_source = ""
        self.target_speed = 0.0

    def reset(self, scenario: Scenario) -> None:
        self.route, self.route_source = build_route(scenario)
        ego = scenario.ego
        t = ROLLOUT_START
        h = ego.heading[: t + 1]
        lon = ego.velocity[: t + 1, 0] * np.cos(h) + ego.velocity[: t + 1, 1] * np.sin(h)
        lon = np.where(np.isfinite(lon), lon, 0.0)
        v_now = float(max(0.0, lon[t]))
        recent_max = float(np.max(lon[max(0, t - RECENT_WINDOW) : t + 1]))
        if self.fixed_target_speed is not None:
            target = float(self.fixed_target_speed)
        elif v_now < STOPPED_SPEED:
            target = recent_max if recent_max >= STOPPED_SPEED else 0.0
        else:
            target = max(v_now, recent_max)
        self.target_speed = float(np.clip(target, 0.0, min(TARGET_SPEED_CAP, MAX_SPEED)))

    def _leader(self, observation: Observation, s_ego: float) -> tuple[float, float] | None:
        """Return ``(gap, leader_speed_along_route)`` of the nearest in-corridor leader."""
        assert self.route is not None
        agents = observation.agents
        if not agents:
            return None
        xy = np.array([[a.x, a.y] for a in agents])
        s_a, d_a = self.route.project_many(xy)
        ahead = s_a > s_ego
        if not np.any(ahead):
            return None
        route_h = self.route.heading_at(s_a)
        lengths = np.array([a.length for a in agents])
        widths = np.array([a.width for a in agents])
        dh = np.array([a.heading for a in agents]) - route_h
        half_extent = 0.5 * lengths * np.abs(np.sin(dh)) + 0.5 * widths * np.abs(np.cos(dh))
        half_lon = 0.5 * lengths * np.abs(np.cos(dh)) + 0.5 * widths * np.abs(np.sin(dh))
        in_corridor = np.abs(d_a) <= half_extent + 0.5 * EGO_WIDTH + CORRIDOR_MARGIN
        cand = np.flatnonzero(ahead & in_corridor)
        if cand.size == 0:
            return None
        gaps = s_a[cand] - s_ego - half_lon[cand] - 0.5 * EGO_LENGTH
        j = int(cand[int(np.argmin(gaps))])
        lead = agents[j]
        v_lead = lead.vx * math.cos(route_h[j]) + lead.vy * math.sin(route_h[j])
        return float(gaps.min()), float(v_lead if np.isfinite(v_lead) else 0.0)

    def desired_speed_at(self, s: float, speed: float) -> float:
        assert self.route is not None
        lookahead = CURVATURE_LOOKAHEAD_BASE_M + CURVATURE_LOOKAHEAD_TIME_S * speed
        kappa = self.route.max_abs_curvature_ahead(s, lookahead)
        if kappa < 1e-4:
            return self.target_speed
        return float(min(self.target_speed, math.sqrt(CURVATURE_LAT_ACCEL / kappa)))

    def plan(self, observation: Observation) -> PlanResult:
        assert self.route is not None
        route = self.route
        state = observation.ego
        center = np.asarray(observation.ego_center, dtype=np.float64)
        s0, d0 = route.project(center)
        v = float(state.speed)
        leader = self._leader(observation, s0)

        n = self.horizon_steps
        s_arr = np.empty(n)
        v_arr = np.empty(n)
        s = s0
        for k in range(n):
            v_des = self.desired_speed_at(s, v)
            accel = -v / DT if v_des < 0.1 else IDM_MAX_ACCEL * (1.0 - (v / v_des) ** IDM_EXPONENT)
            if leader is not None:
                gap0, v_lead = leader
                # The leader keeps its current speed along the route.
                gap = max(gap0 + v_lead * k * DT - (s - s0), IDM_GAP_FLOOR)
                dv = v - v_lead
                s_star = IDM_MIN_GAP + max(
                    0.0,
                    v * IDM_TIME_HEADWAY
                    + v * dv / (2.0 * math.sqrt(IDM_MAX_ACCEL * IDM_COMFORT_DECEL)),
                )
                accel -= IDM_MAX_ACCEL * (s_star / gap) ** 2
            accel = float(np.clip(accel, -IDM_MAX_DECEL, MAX_ACCEL))
            v_next = float(np.clip(v + accel * DT, 0.0, MAX_SPEED))
            s = s + 0.5 * (v + v_next) * DT
            v = v_next
            s_arr[k] = s
            v_arr[k] = v

        # Lateral offset decays to the centerline over a distance that grows with speed.
        blend = max(LAT_BLEND_MIN_M, LAT_BLEND_TIME_S * max(state.speed, 1.0))
        ds = np.maximum(s_arr - s0, 0.0)
        d_arr = d0 * np.exp(-ds / blend)
        pts, route_h = route.to_cartesian(s_arr, d_arr)
        chain = np.vstack([center[None, :], pts])
        diffs = np.diff(chain, axis=0)
        seg_len = np.hypot(diffs[:, 0], diffs[:, 1])
        headings = route_h.copy()
        moving = seg_len > 0.02
        headings[moving] = np.arctan2(diffs[moving, 1], diffs[moving, 0])
        traj = np.column_stack([pts, wrap_angle(headings), v_arr])
        return PlanResult(
            trajectory=traj, info={"leader": leader, "target_speed": self.target_speed}
        )


__all__ = ["HORIZON_STEPS", "RuleBasedPlanner"]
