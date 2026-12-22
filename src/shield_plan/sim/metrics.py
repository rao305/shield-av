"""Closed-loop metrics from section 4 of docs/protocol.md."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np

from shield_plan.sim.geometry import (
    EGO_LENGTH,
    EGO_WIDTH,
    DrivableAreaChecker,
    ReferencePath,
    box_corners,
    signed_box_distance,
)
from shield_plan.sim.kinematics import DT, WHEELBASE, wrap_angle
from shield_plan.sim.traffic import AgentState

# nuPlan comfort bounds (protocol section 4.4).
COMFORT_MIN_LON_ACCEL = -4.05
COMFORT_MAX_LON_ACCEL = 2.40
COMFORT_MAX_LAT_ACCEL = 4.89
COMFORT_MAX_LON_JERK = 4.13
COMFORT_MAX_JERK_MAGNITUDE = 8.37
COMFORT_MAX_YAW_RATE = 0.95

LOW_DISPLACEMENT_M = 5.0
PROGRESS_CLIP_MAX = 1.5
INTERVENTION_TOLERANCE = 1e-3

BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_SEED = 2026


@dataclass
class RolloutRecord:
    """Step-by-step record of one closed-loop rollout.

    Ego state arrays cover timesteps 49..109 (index 0 is the rollout start). Per-step controls
    and agent lists cover the 60 rollout steps that produce timesteps 50..109.
    """

    scenario_id: str
    traffic_mode: str
    timesteps: np.ndarray  # (61,) 49..109
    ego_center: np.ndarray  # (61, 2)
    ego_heading: np.ndarray  # (61,)
    ego_speed: np.ndarray  # (61,)
    ego_steering: np.ndarray  # (61,) steering after each step, index 0 is the initial angle
    accel_cmd: np.ndarray  # (60,) applied acceleration
    agents: list[list[AgentState]]  # agents at timesteps 50..109
    planned: list = field(default_factory=list)
    proposed_control: np.ndarray | None = None  # (60, 2) proposal before the shield
    executed_control: np.ndarray | None = None  # (60, 2) control executed after the shield
    fallback_used: np.ndarray | None = None  # (60,)
    shielded: bool = False
    tick_ms: np.ndarray | None = None  # (60,)
    logged_ego_xy: np.ndarray | None = None  # (110, 2) logged AV centers
    initial_accel: tuple[float, float] | None = None  # (a_lon, a_lat) at timestep 49


@dataclass
class ScenarioMetrics:
    scenario_id: str
    traffic_mode: str
    collision: bool
    collision_step: int | None
    collision_agent_type: str | None
    collision_passive: bool
    at_fault_collision: bool
    min_clearance_m: float
    off_road: bool
    off_road_step: int | None
    max_off_road_m: float
    reference_length_m: float
    moving_reference: bool
    route_progress_raw: float
    route_progress_clipped: float
    distance_travelled_m: float
    max_lon_accel: float
    min_lon_accel: float
    max_lat_accel: float
    rms_lon_accel: float
    p95_lon_accel: float
    rms_lat_accel: float
    p95_lat_accel: float
    rms_lon_jerk: float
    p95_lon_jerk: float
    rms_lat_jerk: float
    p95_lat_jerk: float
    comfort_violation: bool
    shield_intervention_tick_rate: float
    shield_intervened: bool
    fallback_tick_rate: float
    tick_ms_p50: float
    tick_ms_p95: float

    def to_dict(self) -> dict:
        return asdict(self)


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x)))) if x.size else 0.0


def _p95_abs(x: np.ndarray) -> float:
    return float(np.percentile(np.abs(x), 95)) if x.size else 0.0


def dynamics_series(record: RolloutRecord):
    """Longitudinal/lateral acceleration, jerk, and yaw rate over the rollout ticks.

    The jerk at the first rollout tick uses ``record.initial_accel``, the acceleration at
    timestep 49. When that is missing, the first jerk sample is set to zero.
    """
    v = record.ego_speed
    a_lon = np.diff(v) / DT
    steer = record.ego_steering[1:]
    a_lat = v[1:] ** 2 * np.tan(steer) / WHEELBASE
    yaw_rate = np.array(
        [
            float(wrap_angle(record.ego_heading[k] - record.ego_heading[k - 1])) / DT
            for k in range(1, len(v))
        ]
    )
    if record.initial_accel is None:
        a0_lon, a0_lat = float(a_lon[0]), float(a_lat[0])
    else:
        a0_lon, a0_lat = record.initial_accel
    j_lon = np.diff(np.concatenate([[a0_lon], a_lon])) / DT
    j_lat = np.diff(np.concatenate([[a0_lat], a_lat])) / DT
    return a_lon, a_lat, j_lon, j_lat, yaw_rate


def _rear_third_overlap(ego_center, ego_heading: float, agent: AgentState) -> bool:
    """Whether the agent box overlaps the rear third of the ego box."""
    third = EGO_LENGTH / 3.0
    cx = ego_center[0] - third * math.cos(ego_heading)
    cy = ego_center[1] - third * math.sin(ego_heading)
    rear = box_corners(np.array([[cx, cy]]), [ego_heading], [third], [EGO_WIDTH])
    other = box_corners(
        np.array([[agent.x, agent.y]]), [agent.heading], [agent.length], [agent.width]
    )
    overlap, _ = signed_box_distance(rear, [ego_heading], other, [agent.heading])
    return bool(overlap[0])


def collision_metrics(record: RolloutRecord) -> dict:
    collision = False
    first_step = None
    first_type = None
    first_step_at_fault = False
    min_clear = math.inf
    for k, agents in enumerate(record.agents):
        if not agents:
            continue
        ec = record.ego_center[k + 1]
        eh = float(record.ego_heading[k + 1])
        ego_corners = box_corners(ec.reshape(1, 2), [eh], [EGO_LENGTH], [EGO_WIDTH])
        centers = np.array([[a.x, a.y] for a in agents])
        headings = np.array([a.heading for a in agents])
        lengths = np.array([a.length for a in agents])
        widths = np.array([a.width for a in agents])
        other = box_corners(centers, headings, lengths, widths)
        overlap, signed = signed_box_distance(ego_corners, [eh], other, headings)
        min_clear = min(min_clear, float(signed.min()))
        for j in np.flatnonzero(overlap):
            agent = agents[int(j)]
            rel = np.array([agent.x, agent.y]) - ec
            behind = float(rel[0] * math.cos(eh) + rel[1] * math.sin(eh)) < 0.0
            passive = behind and _rear_third_overlap(ec, eh, agent)
            if not collision:
                collision = True
                first_step = int(record.timesteps[k + 1])
                first_type = agent.object_type
            # Fault is decided at the first timestep with a collision.
            if int(record.timesteps[k + 1]) == first_step and not passive:
                first_step_at_fault = True
    return {
        "collision": collision,
        "collision_step": first_step,
        "collision_agent_type": first_type,
        "collision_passive": bool(collision and not first_step_at_fault),
        "at_fault_collision": bool(collision and first_step_at_fault),
        "min_clearance_m": float(min_clear) if math.isfinite(min_clear) else math.inf,
    }


def offroad_metrics(record: RolloutRecord, checker: DrivableAreaChecker) -> dict:
    off_road = False
    first = None
    max_out = 0.0
    for k in range(1, len(record.timesteps)):
        flag, out, _ = checker.ego_query(record.ego_center[k], float(record.ego_heading[k]))
        if flag:
            if not off_road:
                off_road = True
                first = int(record.timesteps[k])
            max_out = max(max_out, out)
    return {"off_road": off_road, "off_road_step": first, "max_off_road_m": max_out}


def progress_metrics(record: RolloutRecord) -> dict:
    logged = record.logged_ego_xy
    if logged is None:
        raise ValueError("record has no logged ego path")
    ref_pts = logged[49:110]
    l_ref = float(np.linalg.norm(np.diff(ref_pts, axis=0), axis=1).sum())
    travelled = float(np.linalg.norm(np.diff(record.ego_center, axis=0), axis=1).sum())
    if l_ref > 1e-6:
        ref = ReferencePath(ref_pts)
        s_end, _, _ = ref.project(record.ego_center[-1])
        raw = float(s_end / l_ref)
        clipped = float(np.clip(raw, 0.0, PROGRESS_CLIP_MAX))
    else:
        raw = math.nan
        clipped = math.nan
    return {
        "reference_length_m": l_ref,
        "moving_reference": bool(l_ref >= LOW_DISPLACEMENT_M),
        "route_progress_raw": raw,
        "route_progress_clipped": clipped,
        "distance_travelled_m": travelled,
    }


def intervention_metrics(record: RolloutRecord) -> dict:
    n = len(record.agents)
    zero = {
        "shield_intervention_tick_rate": 0.0,
        "shield_intervened": False,
        "fallback_tick_rate": 0.0,
    }
    if not record.shielded or record.proposed_control is None or record.executed_control is None:
        return zero
    diff = np.abs(record.executed_control - record.proposed_control)
    ticks = (diff[:, 0] > INTERVENTION_TOLERANCE) | (diff[:, 1] > INTERVENTION_TOLERANCE)
    if record.fallback_used is not None:
        fallback = np.asarray(record.fallback_used, dtype=bool)
    else:
        fallback = np.zeros(n, dtype=bool)
    ticks = ticks | fallback
    return {
        "shield_intervention_tick_rate": float(ticks.sum() / max(n, 1)),
        "shield_intervened": bool(ticks.any()),
        "fallback_tick_rate": float(fallback.sum() / max(n, 1)),
    }


def compute_scenario_metrics(
    record: RolloutRecord, checker: DrivableAreaChecker
) -> ScenarioMetrics:
    col = collision_metrics(record)
    off = offroad_metrics(record, checker)
    prog = progress_metrics(record)
    a_lon, a_lat, j_lon, j_lat, yaw_rate = dynamics_series(record)
    jerk_mag = np.hypot(j_lon, j_lat)
    uncomfortable = bool(
        np.any(a_lon < COMFORT_MIN_LON_ACCEL)
        or np.any(a_lon > COMFORT_MAX_LON_ACCEL)
        or np.any(np.abs(a_lat) > COMFORT_MAX_LAT_ACCEL)
        or np.any(np.abs(j_lon) > COMFORT_MAX_LON_JERK)
        or np.any(jerk_mag > COMFORT_MAX_JERK_MAGNITUDE)
        or np.any(np.abs(yaw_rate) > COMFORT_MAX_YAW_RATE)
    )
    inter = intervention_metrics(record)
    tick = record.tick_ms if record.tick_ms is not None else np.zeros(0)
    return ScenarioMetrics(
        scenario_id=record.scenario_id,
        traffic_mode=record.traffic_mode,
        **col,
        **off,
        **prog,
        max_lon_accel=float(a_lon.max()),
        min_lon_accel=float(a_lon.min()),
        max_lat_accel=float(np.abs(a_lat).max()),
        rms_lon_accel=_rms(a_lon),
        p95_lon_accel=_p95_abs(a_lon),
        rms_lat_accel=_rms(a_lat),
        p95_lat_accel=_p95_abs(a_lat),
        rms_lon_jerk=_rms(j_lon),
        p95_lon_jerk=_p95_abs(j_lon),
        rms_lat_jerk=_rms(j_lat),
        p95_lat_jerk=_p95_abs(j_lat),
        comfort_violation=uncomfortable,
        **inter,
        tick_ms_p50=float(np.percentile(tick, 50)) if tick.size else math.nan,
        tick_ms_p95=float(np.percentile(tick, 95)) if tick.size else math.nan,
    )


def bootstrap_ci(
    values: np.ndarray,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Percentile bootstrap interval of the mean over scenarios (95% by default)."""
    x = np.asarray(values, dtype=np.float64).reshape(-1)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return (math.nan, math.nan)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(n_resamples, x.size))
    means = x[idx].mean(axis=1)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def paired_bootstrap_difference(
    a: np.ndarray,
    b: np.ndarray,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Mean of ``a - b`` over paired scenarios and its bootstrap interval.

    Returns ``(difference, ci_low, ci_high)``.
    """
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    if a.shape != b.shape:
        raise ValueError("paired arrays must have the same length")
    diff = a - b
    lo, hi = bootstrap_ci(diff, n_resamples=n_resamples, seed=seed, alpha=alpha)
    return float(np.mean(diff)), lo, hi


def aggregate_metrics(metrics: list[ScenarioMetrics], tick_ms: np.ndarray | None = None) -> dict:
    """Aggregate per-scenario metrics. Rates are fractions of scenarios."""
    n = len(metrics)
    if n == 0:
        return {}
    moving = [m for m in metrics if m.moving_reference]
    low = [m for m in metrics if not m.moving_reference]

    def rate(flags) -> float:
        return float(np.mean([bool(f) for f in flags]))

    collision = np.array([m.collision for m in metrics], dtype=float)
    out = {
        "num_scenarios": n,
        "collision_rate": rate(collision),
        "at_fault_collision_rate": rate([m.at_fault_collision for m in metrics]),
        "passive_collision_rate": rate([m.collision_passive for m in metrics]),
        "off_road_rate": rate([m.off_road for m in metrics]),
        "comfort_violation_rate": rate([m.comfort_violation for m in metrics]),
        "num_moving_reference": len(moving),
        "progress_moving_mean": float(np.mean([m.route_progress_clipped for m in moving]))
        if moving
        else math.nan,
        "progress_moving_raw_mean": float(np.mean([m.route_progress_raw for m in moving]))
        if moving
        else math.nan,
        "num_low_displacement": len(low),
        "low_displacement_distance_mean_m": float(np.mean([m.distance_travelled_m for m in low]))
        if low
        else math.nan,
        "shield_intervention_tick_rate": float(
            np.mean([m.shield_intervention_tick_rate for m in metrics])
        ),
        "shield_intervention_scenario_rate": rate([m.shield_intervened for m in metrics]),
        "fallback_tick_rate": float(np.mean([m.fallback_tick_rate for m in metrics])),
        "collision_rate_ci95": bootstrap_ci(collision),
        "off_road_rate_ci95": bootstrap_ci([m.off_road for m in metrics]),
    }
    if tick_ms is not None and len(tick_ms):
        t = np.asarray(tick_ms, dtype=np.float64)
    else:
        t = np.array([m.tick_ms_p50 for m in metrics], dtype=np.float64)
    out.update(
        {
            "tick_ms_p50": float(np.percentile(t, 50)),
            "tick_ms_p95": float(np.percentile(t, 95)),
            "tick_ms_p99": float(np.percentile(t, 99)),
            "tick_ms_max": float(t.max()),
        }
    )
    return out
