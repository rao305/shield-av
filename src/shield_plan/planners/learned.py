"""Ego-centric behavior cloning policy with attention over agents and pure-NumPy inference.

The policy encodes the ego state, the local route centerline, and the surrounding agents,
pools the agent encodings with a single attention layer, and regresses 30 future ego waypoints
(3.0 s at 10 Hz) in the ego frame. Training uses PyTorch (see scripts/train_policy.py); closed
loop inference uses the NumPy forward pass below, so evaluation needs no deep-learning
framework.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from shield_plan.data.schema import Scenario
from shield_plan.planners.features import (
    AGENT_FEATURES,
    AGENTS_DIM,
    CENTERLINE_DIM,
    EGO_DIM,
    FEATURE_DIM,
    NUM_AGENTS,
    OUTPUT_STEPS,
    PROBE_DIM,
    EgoHistory,
    build_features,
    from_ego_frame,
)
from shield_plan.planners.route import RouteCenterline, build_route
from shield_plan.sim.engine import ROLLOUT_START, Observation, PlanResult
from shield_plan.sim.geometry import DrivableAreaChecker
from shield_plan.sim.kinematics import wrap_angle

D_MODEL = 64
HIDDEN = 128
WAYPOINT_SCALE = 10.0
# Bounds normalized inputs so rarely varying features cannot explode on unseen scenes.
NORM_CLIP = 10.0


def parameter_shapes() -> dict[str, tuple[int, ...]]:
    return {
        "ego_w1": (EGO_DIM, HIDDEN),
        "ego_b1": (HIDDEN,),
        "ego_w2": (HIDDEN, D_MODEL),
        "ego_b2": (D_MODEL,),
        "center_w1": (CENTERLINE_DIM, HIDDEN),
        "center_b1": (HIDDEN,),
        "center_w2": (HIDDEN, D_MODEL),
        "center_b2": (D_MODEL,),
        "probe_w": (PROBE_DIM, D_MODEL),
        "probe_b": (D_MODEL,),
        "agent_w1": (AGENT_FEATURES, D_MODEL),
        "agent_b1": (D_MODEL,),
        "agent_w2": (D_MODEL, D_MODEL),
        "agent_b2": (D_MODEL,),
        "query_w": (2 * D_MODEL, D_MODEL),
        "query_b": (D_MODEL,),
        "key_w": (D_MODEL, D_MODEL),
        "key_b": (D_MODEL,),
        "value_w": (D_MODEL, D_MODEL),
        "value_b": (D_MODEL,),
        "head_w1": (4 * D_MODEL, HIDDEN),
        "head_b1": (HIDDEN,),
        "head_w2": (HIDDEN, HIDDEN),
        "head_b2": (HIDDEN,),
        "head_w3": (HIDDEN, 2 * OUTPUT_STEPS),
        "head_b3": (2 * OUTPUT_STEPS,),
        "input_mean": (FEATURE_DIM,),
        "input_std": (FEATURE_DIM,),
    }


def parameter_count(params: dict[str, np.ndarray] | None = None) -> int:
    shapes = parameter_shapes()
    return int(
        sum(
            int(np.prod(shape))
            for name, shape in shapes.items()
            if name not in ("input_mean", "input_std")
        )
    )


def init_parameters(seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    params = {}
    for name, shape in parameter_shapes().items():
        if name == "input_mean":
            params[name] = np.zeros(shape)
        elif name == "input_std":
            params[name] = np.ones(shape)
        elif (
            name.endswith("b1") or name.endswith("b2") or name.endswith("b3") or name.endswith("_b")
        ):
            params[name] = np.zeros(shape)
        else:
            fan_in = shape[0]
            params[name] = rng.normal(0.0, np.sqrt(2.0 / fan_in), size=shape)
    return params


def save_parameters(params: dict[str, np.ndarray], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{k: np.asarray(v, dtype=np.float32) for k, v in params.items()})


def load_parameters(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path) as data:
        params = {k: np.asarray(data[k], dtype=np.float64) for k in data.files}
    missing = set(parameter_shapes()) - set(params)
    if missing:
        raise ValueError(f"{path}: missing parameters {sorted(missing)}")
    return params


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


def forward_numpy(params: dict[str, np.ndarray], features: np.ndarray) -> np.ndarray:
    """Predict waypoints for features of shape (F,) or (B, F). Returns (B, 30, 2) in metres."""
    p = params
    x = np.atleast_2d(np.asarray(features, dtype=np.float64))
    x = np.clip((x - p["input_mean"]) / p["input_std"], -NORM_CLIP, NORM_CLIP)
    ego = x[:, :EGO_DIM]
    center = x[:, EGO_DIM : EGO_DIM + CENTERLINE_DIM]
    agents = x[:, EGO_DIM + CENTERLINE_DIM : EGO_DIM + CENTERLINE_DIM + AGENTS_DIM]
    probes = x[:, EGO_DIM + CENTERLINE_DIM + AGENTS_DIM :]

    ego_h = _relu(_relu(ego @ p["ego_w1"] + p["ego_b1"]) @ p["ego_w2"] + p["ego_b2"])
    center_h = _relu(
        _relu(center @ p["center_w1"] + p["center_b1"]) @ p["center_w2"] + p["center_b2"]
    )
    probe_h = _relu(probes @ p["probe_w"] + p["probe_b"])

    b = x.shape[0]
    a = agents.reshape(b, NUM_AGENTS, AGENT_FEATURES)
    agent_h = _relu(_relu(a @ p["agent_w1"] + p["agent_b1"]) @ p["agent_w2"] + p["agent_b2"])
    valid = a[:, :, -3] > 0.5

    query = np.concatenate([ego_h, center_h], axis=1) @ p["query_w"] + p["query_b"]
    keys = agent_h @ p["key_w"] + p["key_b"]
    values = agent_h @ p["value_w"] + p["value_b"]
    scores = np.einsum("bd,bkd->bk", query, keys) / np.sqrt(D_MODEL)
    scores = np.where(valid, scores, -1.0e9)
    scores = scores - scores.max(axis=1, keepdims=True)
    weights = np.exp(scores) * valid
    denom = weights.sum(axis=1, keepdims=True)
    weights = np.where(denom > 0, weights / np.maximum(denom, 1e-12), 0.0)
    pooled = np.einsum("bk,bkd->bd", weights, values)

    h = np.concatenate([ego_h, center_h, probe_h, pooled], axis=1)
    h = _relu(h @ p["head_w1"] + p["head_b1"])
    h = _relu(h @ p["head_w2"] + p["head_b2"])
    out = h @ p["head_w3"] + p["head_b3"]
    return out.reshape(b, OUTPUT_STEPS, 2) * WAYPOINT_SCALE


def build_torch_model():
    """Return a PyTorch module with the same architecture (requires torch)."""
    import torch
    from torch import nn

    class ScenePolicy(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            shapes = parameter_shapes()
            for name, shape in shapes.items():
                tensor = torch.zeros(shape) if name.startswith("input_") else torch.empty(shape)
                if name == "input_std":
                    tensor = torch.ones(shape)
                if name.startswith("input_"):
                    self.register_buffer(name, tensor)
                else:
                    self.register_parameter(name, nn.Parameter(tensor))
            self.reset_parameters()

        def reset_parameters(self) -> None:
            params = init_parameters(0)
            with torch.no_grad():
                for name, value in params.items():
                    getattr(self, name).copy_(torch.as_tensor(value, dtype=torch.float32))

        def set_normalization(self, mean: np.ndarray, std: np.ndarray) -> None:
            with torch.no_grad():
                self.input_mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
                self.input_std.copy_(torch.as_tensor(std, dtype=torch.float32))

        def forward(self, features):
            p = self
            x = torch.clamp((features - p.input_mean) / p.input_std, min=-NORM_CLIP, max=NORM_CLIP)
            ego = x[:, :EGO_DIM]
            center = x[:, EGO_DIM : EGO_DIM + CENTERLINE_DIM]
            agents = x[:, EGO_DIM + CENTERLINE_DIM : EGO_DIM + CENTERLINE_DIM + AGENTS_DIM]
            probes = x[:, EGO_DIM + CENTERLINE_DIM + AGENTS_DIM :]
            relu = torch.relu
            ego_h = relu(relu(ego @ p.ego_w1 + p.ego_b1) @ p.ego_w2 + p.ego_b2)
            center_h = relu(relu(center @ p.center_w1 + p.center_b1) @ p.center_w2 + p.center_b2)
            probe_h = relu(probes @ p.probe_w + p.probe_b)
            b = x.shape[0]
            a = agents.reshape(b, NUM_AGENTS, AGENT_FEATURES)
            agent_h = relu(relu(a @ p.agent_w1 + p.agent_b1) @ p.agent_w2 + p.agent_b2)
            valid = a[:, :, -3] > 0.5
            query = torch.cat([ego_h, center_h], dim=1) @ p.query_w + p.query_b
            keys = agent_h @ p.key_w + p.key_b
            values = agent_h @ p.value_w + p.value_b
            scores = torch.einsum("bd,bkd->bk", query, keys) / float(np.sqrt(D_MODEL))
            scores = scores.masked_fill(~valid, -1.0e9)
            weights = torch.softmax(scores, dim=1) * valid
            weights = weights / weights.sum(dim=1, keepdim=True).clamp(min=1e-12)
            pooled = torch.einsum("bk,bkd->bd", weights, values)
            h = torch.cat([ego_h, center_h, probe_h, pooled], dim=1)
            h = relu(h @ p.head_w1 + p.head_b1)
            h = relu(h @ p.head_w2 + p.head_b2)
            out = h @ p.head_w3 + p.head_b3
            return out.reshape(b, OUTPUT_STEPS, 2) * WAYPOINT_SCALE

        def export_numpy(self) -> dict[str, np.ndarray]:
            out = {}
            for name in parameter_shapes():
                out[name] = getattr(self, name).detach().cpu().numpy().astype(np.float32)
            return out

    return ScenePolicy()


class LearnedPolicyPlanner:
    """Closed-loop planner that runs the behavior cloning policy with NumPy inference."""

    def __init__(self, weights: str | Path | dict[str, np.ndarray] | None = None):
        if weights is None:
            self.params = init_parameters(0)
        elif isinstance(weights, dict):
            self.params = {k: np.asarray(v, dtype=np.float64) for k, v in weights.items()}
        else:
            self.params = load_parameters(weights)
        self.route: RouteCenterline | None = None
        self.checker: DrivableAreaChecker | None = None
        self._xy: list[np.ndarray] = []
        self._heading: list[float] = []
        self._speed: list[float] = []
        self._last_timestep: int | None = None
        self._prev_velocity: dict[str, np.ndarray] = {}

    def reset(self, scenario: Scenario) -> None:
        self.route, _ = build_route(scenario)
        self.checker = DrivableAreaChecker(scenario.map)
        ego = scenario.ego
        t = ROLLOUT_START
        h = ego.heading[: t + 1]
        speed = ego.velocity[: t + 1, 0] * np.cos(h) + ego.velocity[: t + 1, 1] * np.sin(h)
        self._xy = [p.copy() for p in ego.xy[: t + 1]]
        self._heading = [float(v) for v in h]
        self._speed = [float(max(0.0, v)) if np.isfinite(v) else 0.0 for v in speed]
        self._last_timestep = t
        self._prev_velocity = {}

    def _update_history(self, observation: Observation) -> EgoHistory:
        t = observation.timestep
        center = np.asarray(observation.ego_center, dtype=np.float64)
        if self._last_timestep is not None and t > self._last_timestep:
            self._xy.append(center.copy())
            self._heading.append(float(observation.ego.heading))
            self._speed.append(float(observation.ego.speed))
            self._last_timestep = t
        elif self._last_timestep is not None and t == self._last_timestep and t > ROLLOUT_START:
            self._xy[-1] = center.copy()
            self._heading[-1] = float(observation.ego.heading)
            self._speed[-1] = float(observation.ego.speed)
        return EgoHistory(
            xy=np.array(self._xy[-(HISTORY_KEEP):]),
            heading=np.array(self._heading[-(HISTORY_KEEP):]),
            speed=np.array(self._speed[-(HISTORY_KEEP):]),
        )

    def features(self, observation: Observation) -> np.ndarray:
        assert self.route is not None
        history = self._update_history(observation)
        return build_features(
            history, self.route, observation.agents, self.checker, self._prev_velocity
        )

    def predict_ego_frame(self, features: np.ndarray) -> np.ndarray:
        return forward_numpy(self.params, features)[0]

    def plan(self, observation: Observation) -> PlanResult:
        feats = self.features(observation)
        waypoints = self.predict_ego_frame(feats)
        self._prev_velocity = {
            a.track_id: np.array([a.vx, a.vy], dtype=np.float64) for a in observation.agents
        }
        center = np.asarray(observation.ego_center, dtype=np.float64)
        heading = float(observation.ego.heading)
        pts = from_ego_frame(waypoints, center, heading)
        chain = np.vstack([center[None, :], pts])
        diffs = np.diff(chain, axis=0)
        seg = np.hypot(diffs[:, 0], diffs[:, 1])
        headings = np.full(len(pts), heading)
        moving = seg > 0.02
        headings[moving] = np.arctan2(diffs[moving, 1], diffs[moving, 0])
        speeds = seg / 0.1
        traj = np.column_stack([pts, wrap_angle(headings), speeds])
        return PlanResult(trajectory=traj, info={"ego_frame_waypoints": waypoints})


HISTORY_KEEP = 12

__all__ = [
    "LearnedPolicyPlanner",
    "build_torch_model",
    "forward_numpy",
    "init_parameters",
    "load_parameters",
    "parameter_count",
    "save_parameters",
]
