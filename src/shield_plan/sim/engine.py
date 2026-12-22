"""Closed-loop rollout engine and the CP1 sanity planners."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from shield_plan.data.schema import Scenario
from shield_plan.sim.geometry import DrivableAreaChecker
from shield_plan.sim.kinematics import (
    DT,
    WHEELBASE,
    BicycleState,
    TrajectoryTracker,
    initial_state_from_log,
    step,
)
from shield_plan.sim.metrics import (
    RolloutRecord,
    ScenarioMetrics,
    compute_scenario_metrics,
)
from shield_plan.sim.traffic import AgentState, TrafficSimulator

ROLLOUT_START = 49
ROLLOUT_STEPS = 60
WARMUP_TICKS = 20


@dataclass
class Observation:
    """What a planner sees before rollout step ``step`` (1..60).

    ``timestep`` is the current simulated timestep (49 before the first step). The planner
    may use logged states up to timestep 49 and the map, exposed through ``scenario``.
    """

    scenario: Scenario
    step: int
    timestep: int
    ego: BicycleState
    ego_center: np.ndarray
    agents: list[AgentState]
    traffic_mode: str


@dataclass
class PlanResult:
    """Planner output.

    Provide either ``trajectory`` (10 Hz box-center waypoints for the upcoming steps, rows of
    ``(x, y)``, ``(x, y, heading)`` or ``(x, y, heading, speed)``) or ``control``
    ``(accel, steer_command)``. Shielded planners can report the proposal they filtered and
    whether the fallback was used.
    """

    trajectory: np.ndarray | None = None
    control: tuple[float, float] | None = None
    proposed_control: tuple[float, float] | None = None
    shielded: bool = False
    fallback_used: bool = False
    info: dict = field(default_factory=dict)


class Planner(Protocol):
    def reset(self, scenario: Scenario) -> None: ...

    def plan(self, observation: Observation) -> PlanResult: ...


class LoggedAVReplayPlanner:
    """Track the logged AV future through the bicycle model (sanity baseline)."""

    def __init__(self) -> None:
        self._traj: np.ndarray | None = None

    def reset(self, scenario: Scenario) -> None:
        ego = scenario.ego
        self._traj = np.column_stack([ego.xy, ego.heading])

    def plan(self, observation: Observation) -> PlanResult:
        assert self._traj is not None
        return PlanResult(trajectory=self._traj[observation.timestep + 1 : 110])


class ConstantVelocityPlanner:
    """Hold the speed and heading of the ego at timestep 49 and drive straight."""

    def __init__(self) -> None:
        self._origin = np.zeros(2)
        self._heading = 0.0
        self._speed = 0.0

    def reset(self, scenario: Scenario) -> None:
        ego = scenario.ego
        self._origin = ego.xy[ROLLOUT_START].copy()
        self._heading = float(ego.heading[ROLLOUT_START])
        h = self._heading
        v = ego.velocity[ROLLOUT_START]
        self._speed = float(max(0.0, v[0] * math.cos(h) + v[1] * math.sin(h)))

    def plan(self, observation: Observation) -> PlanResult:
        direction = np.array([math.cos(self._heading), math.sin(self._heading)])
        ks = np.arange(observation.step, ROLLOUT_STEPS + 1, dtype=np.float64)
        pts = self._origin[None, :] + np.outer(ks * DT * self._speed, direction)
        traj = np.column_stack(
            [pts, np.full(len(ks), self._heading), np.full(len(ks), self._speed)]
        )
        return PlanResult(trajectory=traj)


def _initial_accel(scenario: Scenario, state: BicycleState) -> tuple[float, float]:
    ego = scenario.ego
    t = ROLLOUT_START

    def lon_speed(k: int) -> float:
        h = ego.heading[k]
        return float(ego.velocity[k, 0] * math.cos(h) + ego.velocity[k, 1] * math.sin(h))

    a_lon = (lon_speed(t) - lon_speed(t - 1)) / DT
    a_lat = state.speed**2 * math.tan(state.steering) / WHEELBASE
    return float(a_lon), float(a_lat)


@dataclass
class RolloutResult:
    record: RolloutRecord
    metrics: ScenarioMetrics


class ClosedLoopSimulator:
    """Runs 60-step closed-loop rollouts of a planner on one scenario."""

    def __init__(
        self,
        traffic_mode: str = "log_replay",
        tracker: TrajectoryTracker | None = None,
        warmup_ticks: int = WARMUP_TICKS,
    ):
        self.traffic_mode = traffic_mode
        self.tracker = tracker or TrajectoryTracker()
        self.warmup_ticks = warmup_ticks
        self._checkers: dict[str, DrivableAreaChecker] = {}

    def checker(self, scenario: Scenario) -> DrivableAreaChecker:
        if scenario.scenario_id not in self._checkers:
            self._checkers[scenario.scenario_id] = DrivableAreaChecker(scenario.map)
        return self._checkers[scenario.scenario_id]

    def rollout(self, scenario: Scenario, planner: Planner) -> RolloutResult:
        planner.reset(scenario)
        ego_log = scenario.ego
        state = initial_state_from_log(ego_log.xy, ego_log.heading, ego_log.velocity)
        traffic = TrafficSimulator(scenario, self.traffic_mode, ROLLOUT_START)

        centers = [np.array(state.center)]
        headings = [state.heading]
        speeds = [state.speed]
        steerings = [state.steering]
        accels: list[float] = []
        agents_log: list[list[AgentState]] = []
        planned: list = []
        proposed: list[tuple[float, float]] = []
        executed: list[tuple[float, float]] = []
        fallback: list[bool] = []
        tick_ms: list[float] = []
        shielded = False

        if self.warmup_ticks > 0:
            obs0 = Observation(
                scenario,
                1,
                ROLLOUT_START,
                state,
                np.array(state.center),
                traffic.agents_at(ROLLOUT_START),
                self.traffic_mode,
            )
            for _ in range(self.warmup_ticks):
                planner.plan(obs0)
            planner.reset(scenario)

        for k in range(1, ROLLOUT_STEPS + 1):
            t_now = ROLLOUT_START + k - 1
            obs = Observation(
                scenario,
                k,
                t_now,
                state,
                np.array(state.center),
                traffic.agents_at(t_now),
                self.traffic_mode,
            )
            t0 = time.perf_counter()
            result = planner.plan(obs)
            if result.control is not None:
                accel_cmd, steer_cmd = result.control
            elif result.trajectory is not None:
                accel_cmd, steer_cmd = 0.0, state.steering
            else:
                accel_cmd, steer_cmd = 0.0, state.steering
            t1 = time.perf_counter()
            tick_ms.append((t1 - t0) * 1000.0)
            if result.control is None and result.trajectory is not None:
                accel_cmd, steer_cmd = self.tracker.control(state, result.trajectory, 0)

            state, applied = step(state, float(accel_cmd), float(steer_cmd))
            center = np.array(state.center)
            traffic.advance(center, state.speed, state.heading)

            centers.append(center)
            headings.append(state.heading)
            speeds.append(state.speed)
            steerings.append(state.steering)
            accels.append(applied[0])
            agents_log.append(traffic.agents_at(ROLLOUT_START + k))
            planned.append(result.trajectory)
            executed.append((float(accel_cmd), float(steer_cmd)))
            if result.proposed_control is not None:
                proposed.append(result.proposed_control)
            else:
                proposed.append((float(accel_cmd), float(steer_cmd)))
            fallback.append(bool(result.fallback_used))
            shielded = shielded or bool(result.shielded)

        record = RolloutRecord(
            scenario_id=scenario.scenario_id,
            traffic_mode=self.traffic_mode,
            timesteps=np.arange(ROLLOUT_START, ROLLOUT_START + ROLLOUT_STEPS + 1),
            ego_center=np.array(centers),
            ego_heading=np.array(headings),
            ego_speed=np.array(speeds),
            ego_steering=np.array(steerings),
            accel_cmd=np.array(accels),
            agents=agents_log,
            planned=planned,
            proposed_control=np.array(proposed),
            executed_control=np.array(executed),
            fallback_used=np.array(fallback, dtype=bool),
            shielded=shielded,
            tick_ms=np.array(tick_ms),
            logged_ego_xy=ego_log.xy.copy(),
            initial_accel=_initial_accel(
                scenario, initial_state_from_log(ego_log.xy, ego_log.heading, ego_log.velocity)
            ),
        )
        metrics = compute_scenario_metrics(record, self.checker(scenario))
        return RolloutResult(record=record, metrics=metrics)
