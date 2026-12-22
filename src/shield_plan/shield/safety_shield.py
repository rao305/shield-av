"""Hard real-time safety shield around any planner.

At every tick the shield rolls the base planner's proposal through the simulator's tracker
and bicycle model, and checks the predicted motion for collisions with constant-velocity
predictions of the surrounding agents, departures from the drivable area, and commands beyond
the kinematic limits. A safe proposal is returned unchanged. Otherwise the shield evaluates a
deterministic Frenet lattice of braking and lateral-offset candidates and returns the
verified-safe candidate closest to the proposal. If no candidate is collision-free over the
horizon, a minimum-risk maneuver brakes along the route.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass

import numpy as np

from shield_plan.data.schema import Scenario
from shield_plan.planners.route import RouteCenterline, build_route
from shield_plan.shield.checks import (
    check_collisions,
    check_kinematics,
    check_off_road,
    predict_agents,
)
from shield_plan.shield.rollout import (
    Rollout,
    rollout_controls,
    rollout_trajectory,
    track_reference_batch,
)
from shield_plan.sim.engine import Observation, PlanResult
from shield_plan.sim.geometry import DrivableAreaChecker
from shield_plan.sim.kinematics import DT, MAX_ACCEL, TrajectoryTracker, wrap_angle

HORIZON_STEPS = 30

# Longitudinal candidate profiles: target acceleration (None keeps the proposal's speed).
LONGITUDINAL_PROFILES: tuple[float | None, ...] = (None, -1.5, -3.0, -4.5, -MAX_ACCEL)
LATERAL_OFFSETS: tuple[float, ...] = (0.0, 0.6, -0.6, 1.2, -1.2)
# Centerline acceleration candidates. They let the ego pull away when a vehicle closes in
# from behind and braking or holding speed would be hit from the rear.
ESCAPE_PROFILES: tuple[float, ...] = (2.0, 4.0)

LATERAL_SHIFT_MIN_M = 6.0
LATERAL_SHIFT_TIME_S = 1.2
PROFILE_MATCH_GAIN = 1.0


@dataclass
class ShieldIntervention:
    intervened: bool
    reason: str
    fallback_mode: str
    min_clearance_m: float
    shield_ms: float
    rear_threat_ignored: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ShieldConfig:
    horizon_steps: int = HORIZON_STEPS
    enable_collision_check: bool = True
    enable_offroad_check: bool = True
    enable_kinematic_check: bool = True
    collision_inflation_m: float = 0.3
    collision_inflation_growth_m_s: float = 0.1
    offroad_margin_m: float = 0.1
    candidate_extra_inflation_m: float = 0.1
    rear_gap_trigger_m: float = 0.3
    ignore_rear_threats: bool = True
    weight_proposal: float = 1.0
    weight_progress: float = 0.15
    weight_lateral: float = 0.5
    weight_brake: float = 0.05


class SafetyShield:
    """Checks proposals and selects safe fallbacks for one scenario at a time."""

    def __init__(self, config: ShieldConfig | None = None, **overrides):
        self.config = config or ShieldConfig()
        for key, value in overrides.items():
            if not hasattr(self.config, key):
                raise TypeError(f"unknown shield option: {key}")
            setattr(self.config, key, value)
        self.route: RouteCenterline | None = None
        self.checker: DrivableAreaChecker | None = None
        self.margin_checker: DrivableAreaChecker | None = None
        self.tracker = TrajectoryTracker()
        self._specs = [(p, o) for p in LONGITUDINAL_PROFILES for o in LATERAL_OFFSETS]
        self._specs += [(p, 0.0) for p in ESCAPE_PROFILES]
        self._num_lattice = len(LONGITUDINAL_PROFILES) * len(LATERAL_OFFSETS)
        self._spec_offsets = np.array([o for _, o in self._specs])
        self._profile_decel = np.array(
            [p for p in LONGITUDINAL_PROFILES[1:]] + list(ESCAPE_PROFILES), dtype=np.float64
        )
        self._escape_speed_cap = 15.0
        self.last_intervention: ShieldIntervention | None = None

    def reset(self, scenario: Scenario) -> None:
        self.route, _ = build_route(scenario)
        self.checker = DrivableAreaChecker(scenario.map)
        margin = max(0.0, self.checker.tolerance - self.config.offroad_margin_m)
        self.margin_checker = DrivableAreaChecker(scenario.map, tolerance=margin)
        self.last_intervention = None

    # ------------------------------------------------------------------ proposals

    def _proposal_rollout(self, observation: Observation, proposal: PlanResult) -> Rollout:
        horizon = self.config.horizon_steps
        state = observation.ego
        if proposal.trajectory is not None:
            return rollout_trajectory(state, proposal.trajectory, horizon)
        if proposal.control is not None:
            accel, steer = proposal.control
            return rollout_controls(
                state,
                np.full((1, horizon), float(accel)),
                np.full((1, horizon), float(steer)),
            )
        return rollout_controls(
            state, np.zeros((1, horizon)), np.full((1, horizon), state.steering)
        )

    # ------------------------------------------------------------------ lattice

    def _lattice(
        self, observation: Observation, proposal_roll: Rollout
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[float | None, float]]]:
        """Reference trajectories for the lattice candidates.

        Returns centers (C, H, 2), headings (C, H), speeds (C, H), and the
        ``(profile, offset)`` of each candidate.
        """
        assert self.route is not None
        route = self.route
        horizon = self.config.horizon_steps
        state = observation.ego
        center = np.asarray(observation.ego_center, dtype=np.float64)
        s0, d0 = route.project(center)

        # Proposal progress and lateral offset along the route, used by the nominal profile.
        prop_centers = proposal_roll.center[0]
        prop_s, prop_d = route.project_many(prop_centers)
        prop_s = np.maximum.accumulate(prop_s)

        specs = self._specs
        c = len(specs)
        steps = np.arange(1, horizon + 1, dtype=np.float64)
        shift = max(LATERAL_SHIFT_MIN_M, LATERAL_SHIFT_TIME_S * max(state.speed, 1.0))

        # Braking profiles: constant deceleration until the vehicle stops.
        v0 = float(state.speed)
        decel = self._profile_decel[:, None]
        v_before = np.maximum(0.0, v0 + decel * (steps[None, :] - 1.0) * DT)
        v_brake = np.maximum(0.0, v0 + decel * steps[None, :] * DT)
        accel_rows = decel[:, 0] > 0.0
        if accel_rows.any():
            cap = np.maximum(v0, self._escape_speed_cap)
            v_brake[accel_rows] = np.minimum(v_brake[accel_rows], cap)
        s_brake = s0 + np.cumsum(0.5 * (v_before + v_brake) * DT, axis=1)

        n_lat = len(LATERAL_OFFSETS)
        s_ref = np.empty((c, horizon))
        v_ref = np.empty((c, horizon))
        s_ref[:n_lat] = prop_s[1 : horizon + 1][None, :]
        v_ref[:n_lat] = proposal_roll.speed[0, 1 : horizon + 1][None, :]
        n_brake = len(LONGITUDINAL_PROFILES) - 1
        brake_end = n_lat + n_brake * n_lat
        s_ref[n_lat:brake_end] = np.repeat(s_brake[:n_brake], n_lat, axis=0)
        v_ref[n_lat:brake_end] = np.repeat(v_brake[:n_brake], n_lat, axis=0)
        s_ref[brake_end:] = s_brake[n_brake:]
        v_ref[brake_end:] = v_brake[n_brake:]

        ds = np.maximum(s_ref - s0, 0.0)
        # Blend toward the target offset, then return to the centerline after 1.5 s.
        w_target = 1.0 - np.exp(-ds / shift)
        back = np.exp(-np.maximum(steps * DT - 1.5, 0.0) / 0.8)
        offsets = self._spec_offsets[:, None]
        d_ref = np.empty((c, horizon))
        d_ref[:n_lat] = prop_d[1 : horizon + 1][None, :] + offsets[:n_lat] * w_target[:n_lat] * back
        d_ref[n_lat:] = d0 * (1.0 - w_target[n_lat:]) + offsets[n_lat:] * w_target[n_lat:] * back
        pts, route_h = route.to_cartesian(s_ref, d_ref)
        chain = np.concatenate([np.repeat(center[None, None, :], c, axis=0), pts], axis=1)
        diffs = np.diff(chain, axis=1)
        seg_len = np.hypot(diffs[..., 0], diffs[..., 1])
        headings = np.array(route_h, dtype=np.float64)
        moving = seg_len > 0.02
        headings[moving] = np.arctan2(diffs[..., 1][moving], diffs[..., 0][moving])
        return pts, wrap_angle(headings), v_ref, specs

    # ------------------------------------------------------------------ main entry

    def filter(
        self, observation: Observation, proposal: PlanResult
    ) -> tuple[PlanResult, ShieldIntervention]:
        t_start = time.perf_counter()
        cfg = self.config
        horizon = cfg.horizon_steps
        state = observation.ego
        prop_roll = self._proposal_rollout(observation, proposal)
        prediction = predict_agents(
            observation.agents,
            observation.ego_center,
            horizon,
            cfg.collision_inflation_m,
            cfg.collision_inflation_growth_m_s,
            ego_speed=float(state.speed),
        )

        col = check_collisions(prop_roll, prediction) if cfg.enable_collision_check else None
        off = (
            check_off_road(prop_roll, self.margin_checker)
            if cfg.enable_offroad_check and self.margin_checker is not None
            else None
        )
        kin = check_kinematics(prop_roll) if cfg.enable_kinematic_check else None

        collision = bool(col.collision[0]) if col is not None else False
        rear_only = bool(col.rear_only[0]) if col is not None else False
        rear_ignored = False
        rear_threat = False
        if (
            not collision
            and cfg.ignore_rear_threats
            and col is not None
            and prediction.num_agents
            and float(col.min_gap[0]) < cfg.rear_gap_trigger_m
            and self._rear_agent_closing(observation, prediction)
        ):
            rear_threat = True
            rear_ignored = True
        if collision and rear_only and cfg.ignore_rear_threats:
            # Braking cannot prevent a rear-end from a vehicle behind, so a predicted rear-only
            # contact does not by itself reject the proposal. The fallback may still pull away.
            collision = False
            rear_ignored = True
            rear_threat = True
        off_road = bool(off.off_road[0]) if off is not None else False
        kinematic = bool(kin[0]) if kin is not None else False
        min_gap = float(col.min_gap[0]) if col is not None else math.inf

        if rear_threat and not (collision or off_road or kinematic):
            escape = self._escape_from_rear(observation, proposal, prop_roll, prediction)
            if escape is None:
                rear_threat = False
            else:
                escape.info = {}
                info = ShieldIntervention(
                    intervened=True,
                    reason="collision",
                    fallback_mode="lattice_safe",
                    min_clearance_m=min_gap,
                    shield_ms=(time.perf_counter() - t_start) * 1000.0,
                    rear_threat_ignored=False,
                )
                self.last_intervention = info
                return escape, info

        if not (collision or off_road or kinematic):
            info = ShieldIntervention(
                intervened=False,
                reason="none",
                fallback_mode="passthrough",
                min_clearance_m=min_gap,
                shield_ms=(time.perf_counter() - t_start) * 1000.0,
                rear_threat_ignored=rear_ignored,
            )
            self.last_intervention = info
            return proposal, info

        if collision and off_road:
            reason = "collision+off_road"
        elif collision:
            reason = "collision"
        elif off_road:
            reason = "off_road"
        else:
            reason = "kinematic"

        result, mode, gap = self._fallback(observation, proposal, prop_roll, prediction)
        info = ShieldIntervention(
            intervened=True,
            reason=reason,
            fallback_mode=mode,
            min_clearance_m=gap,
            shield_ms=(time.perf_counter() - t_start) * 1000.0,
            rear_threat_ignored=rear_ignored,
        )
        self.last_intervention = info
        return result, info

    def _fallback(
        self,
        observation: Observation,
        proposal: PlanResult,
        prop_roll: Rollout,
        prediction,
    ) -> tuple[PlanResult, str, float]:
        cfg = self.config
        state = observation.ego
        pts, headings, speeds, specs = self._lattice(observation, prop_roll)
        rolls = track_reference_batch(state, pts, speeds)

        cand_pred = prediction
        if cfg.candidate_extra_inflation_m > 0 and prediction.num_agents:
            cand_pred = predict_agents(
                observation.agents,
                observation.ego_center,
                cfg.horizon_steps,
                cfg.collision_inflation_m + cfg.candidate_extra_inflation_m,
                cfg.collision_inflation_growth_m_s,
                ego_speed=float(state.speed),
            )
        col = check_collisions(rolls, cand_pred)
        off = (
            check_off_road(rolls, self.margin_checker) if self.margin_checker is not None else None
        )
        collision = col.collision.copy()
        if cfg.ignore_rear_threats:
            collision &= ~col.rear_only
        if not cfg.enable_collision_check:
            collision[:] = False
        off_road = off.off_road if off is not None else np.zeros(len(specs), dtype=bool)
        if not cfg.enable_offroad_check:
            off_road[:] = False
        safe = ~collision & ~off_road

        if safe.any():
            prop_pts = prop_roll.center[0, 1:]
            dist = np.linalg.norm(rolls.center[:, 1:] - prop_pts[None, :, :], axis=2).mean(axis=1)
            progress = np.zeros(len(specs))
            if self.route is not None:
                s_end, _ = self.route.project_many(rolls.center[:, -1])
                progress = s_end - s_end.max()
            lateral = np.array([abs(o) for _, o in specs])
            brake = np.array([0.0 if p is None else abs(p) for p, _ in specs])
            cost = (
                cfg.weight_proposal * dist
                - cfg.weight_progress * progress
                + cfg.weight_lateral * lateral
                + cfg.weight_brake * brake
            )
            cost = np.where(safe, cost, np.inf)
            best = int(np.argmin(cost))
            escape_safe = [
                i for i in np.flatnonzero(safe) if specs[i][0] is not None and specs[i][0] > 0.0
            ]
            if escape_safe and self._rear_agent_closing(observation, prediction):
                # A vehicle is closing in from behind: prefer the strongest safe pull-away.
                best = int(max(escape_safe, key=lambda i: specs[i][0]))
            mode = "lattice_safe"
        else:
            # Minimum-risk maneuver: latest first collision, then largest clearance, preferring
            # candidates that stay on the road and brake hard along the centerline.
            first = col.first_step.astype(np.float64)
            score = 100.0 * first + np.nan_to_num(col.min_gap, neginf=-10.0)
            # Leaving the road is penalized more than any collision-time difference.
            score = np.where(off_road, score - 1.0e6, score)
            centerline = np.array([o == 0.0 for _, o in specs])
            score = np.where(centerline, score + 0.5, score)
            best = int(np.argmax(score))
            mode = "mrm_emergency_brake"

        roll = Rollout(
            center=rolls.center[best : best + 1],
            heading=rolls.heading[best : best + 1],
            speed=rolls.speed[best : best + 1],
            steering=rolls.steering[best : best + 1],
            accel_cmd=rolls.accel_cmd[best : best + 1],
            steer_cmd=rolls.steer_cmd[best : best + 1],
        )
        traj = np.column_stack([roll.center[0, 1:], roll.heading[0, 1:], roll.speed[0, 1:]])
        proposed_control = self._proposal_control(state, proposal)
        result = PlanResult(
            trajectory=traj,
            control=(float(roll.accel_cmd[0, 0]), float(roll.steer_cmd[0, 0])),
            proposed_control=proposed_control,
            shielded=True,
            fallback_used=mode == "mrm_emergency_brake",
        )
        return result, mode, float(col.min_gap[best])

    def _escape_from_rear(
        self,
        observation: Observation,
        proposal: PlanResult,
        prop_roll: Rollout,
        prediction,
    ) -> PlanResult | None:
        """Pick a verified-safe accelerating candidate when a rear-end is predicted."""
        cfg = self.config
        state = observation.ego
        pts, headings, speeds, specs = self._lattice(observation, prop_roll)
        idx = [i for i, (p, _) in enumerate(specs) if p is not None and p > 0.0]
        if not idx:
            return None
        rolls = track_reference_batch(state, pts[idx], speeds[idx])
        col = check_collisions(rolls, prediction)
        off = (
            check_off_road(rolls, self.margin_checker)
            if cfg.enable_offroad_check and self.margin_checker is not None
            else None
        )
        safe = ~col.collision
        if off is not None:
            safe &= ~off.off_road
        if not safe.any():
            return None
        safe_idx = np.flatnonzero(safe)
        pick = int(safe_idx[np.argmax([specs[idx[i]][0] for i in safe_idx])])
        traj = np.column_stack(
            [rolls.center[pick, 1:], rolls.heading[pick, 1:], rolls.speed[pick, 1:]]
        )
        return PlanResult(
            trajectory=traj,
            control=(float(rolls.accel_cmd[pick, 0]), float(rolls.steer_cmd[pick, 0])),
            proposed_control=self._proposal_control(state, proposal),
            shielded=True,
            fallback_used=False,
        )

    def _rear_agent_closing(self, observation: Observation, prediction) -> bool:
        """True when an agent behind the ego is closing the gap along the ego heading."""
        ego = np.asarray(observation.ego_center, dtype=np.float64)
        h = float(observation.ego.heading)
        fwd = np.array([np.cos(h), np.sin(h)])
        ego_speed = float(observation.ego.speed)
        for a in observation.agents:
            rel = np.array([a.x, a.y]) - ego
            lon = float(rel @ fwd)
            lat = float(-rel[0] * fwd[1] + rel[1] * fwd[0])
            if lon >= -0.5 * 4.877 or abs(lat) > 2.5:
                continue
            vx = a.vx if np.isfinite(a.vx) else 0.0
            vy = a.vy if np.isfinite(a.vy) else 0.0
            closing = float(vx * fwd[0] + vy * fwd[1]) - ego_speed
            if closing > 0.1 and np.hypot(rel[0], rel[1]) < 15.0:
                return True
        return False

    def _proposal_control(self, state, proposal: PlanResult) -> tuple[float, float]:
        if proposal.control is not None:
            return (float(proposal.control[0]), float(proposal.control[1]))
        if proposal.trajectory is not None:
            a, s = self.tracker.control(state, proposal.trajectory, 0)
            return (float(a), float(s))
        return (0.0, float(state.steering))


class ShieldedPlanner:
    """Planner wrapper that filters a base planner's output through a safety shield."""

    def __init__(self, base_planner, shield: SafetyShield | None = None):
        self.base_planner = base_planner
        self.shield = shield or SafetyShield()
        self.interventions: list[ShieldIntervention] = []

    def reset(self, scenario: Scenario) -> None:
        self.base_planner.reset(scenario)
        self.shield.reset(scenario)
        self.interventions = []

    def plan(self, observation: Observation) -> PlanResult:
        proposal = self.base_planner.plan(observation)
        result, info = self.shield.filter(observation, proposal)
        self.interventions.append(info)
        if result is proposal:
            # Pass-through: keep the proposal's trajectory and control objects unchanged.
            proposal.proposed_control = self.shield._proposal_control(observation.ego, proposal)
            proposal.shielded = True
            proposal.fallback_used = False
            proposal.info = {**proposal.info, "shield": info.to_dict()}
            return proposal
        result.info = {**result.info, "shield": info.to_dict()}
        return result


__all__ = [
    "SafetyShield",
    "ShieldConfig",
    "ShieldIntervention",
    "ShieldedPlanner",
]
