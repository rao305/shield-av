"""Sampled route centerline with vectorized Frenet conversion for planners and the shield."""

from __future__ import annotations

import math

import numpy as np

from shield_plan.data.schema import Scenario
from shield_plan.sim.geometry import ReferencePath, build_route_centerline

ROUTE_EXTENSION_M = 250.0
SAMPLE_STEP_M = 0.5
SMOOTH_WINDOW_M = 3.0


def _dedupe(points: np.ndarray, min_step: float = 1e-3) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(pts) < 2:
        return pts
    keep = np.ones(len(pts), dtype=bool)
    keep[1:] = np.linalg.norm(np.diff(pts, axis=0), axis=1) > min_step
    return pts[keep]


def extend_route(points: np.ndarray, extension: float = ROUTE_EXTENSION_M) -> np.ndarray:
    """Extend a polyline straight past its end along the final segment direction.

    The route built from the lane graph and the logged AV path ends near the logged AV's final
    position. Without an extension, a planner that drives past that point runs out of route.
    """
    pts = _dedupe(points)
    if len(pts) < 2 or extension <= 0.0:
        return pts
    direction = pts[-1] - pts[-2]
    direction = direction / max(float(np.linalg.norm(direction)), 1e-9)
    steps = np.arange(10.0, extension + 1e-6, 10.0)
    tail = pts[-1][None, :] + steps[:, None] * direction[None, :]
    return np.vstack([pts, tail])


def _smooth(values: np.ndarray, win: int) -> np.ndarray:
    if win <= 1 or len(values) <= 2 * win:
        return values
    kernel = np.ones(win) / win
    padded = np.concatenate([np.full(win, values[0]), values, np.full(win, values[-1])])
    return np.convolve(padded, kernel, mode="same")[win:-win]


class RouteCenterline:
    """Uniformly sampled route with smooth heading and curvature and fast Frenet queries.

    ``s`` is arc length along the route. ``d`` is positive to the left of the route direction.
    Queries outside the sampled range extrapolate along the end tangents.
    """

    def __init__(self, points: np.ndarray, step: float = SAMPLE_STEP_M):
        pts = _dedupe(points)
        if len(pts) < 2:
            raise ValueError("route needs at least two distinct points")
        self.path = ReferencePath(pts)
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        vertex_s = np.concatenate([[0.0], np.cumsum(seg)])
        n = max(3, int(math.ceil(self.path.length / step)) + 1)
        self.s = np.linspace(0.0, self.path.length, n)
        self.step = float(self.s[1] - self.s[0])
        self.xy = np.column_stack(
            [np.interp(self.s, vertex_s, pts[:, 0]), np.interp(self.s, vertex_s, pts[:, 1])]
        )
        d = np.gradient(self.xy, axis=0)
        heading = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
        win = max(1, int(round(SMOOTH_WINDOW_M / self.step)))
        self.heading = _smooth(heading, win)
        self.curvature = _smooth(np.gradient(self.heading, self.s), win)
        self.length = float(self.path.length)
        self._hint_s: float | None = None

    def project(self, point: np.ndarray) -> tuple[float, float]:
        s, d, _ = self.path.project(point)
        return float(s), float(d)

    def project_many(
        self, points: np.ndarray, window_m: float = 30.0
    ) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized projection of (N, 2) points to ``(s, d)``.

        With a hint from the previous call, only route segments within ``window_m`` of the
        hinted arc length are searched, which keeps repeated projections of nearby points
        cheap. Points whose best segment is at the edge of the window, or calls without a
        hint, fall back to the full search.
        """
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        n = len(pts)
        if n == 0:
            return np.zeros(0), np.zeros(0)
        hint = self._hint_s
        seg_count = len(self.path.seg_len)
        if hint is not None and seg_count > 4:
            lo = int(
                np.clip(np.searchsorted(self.path.s_start, hint - window_m) - 1, 0, seg_count - 1)
            )
            hi = int(
                np.clip(np.searchsorted(self.path.s_start, hint + window_m) + 1, lo + 1, seg_count)
            )
            if hi - lo < seg_count:
                s, d, idx = self._project_range(pts, lo, hi)
                edge = ((idx == lo) & (lo > 0)) | ((idx == hi - 1) & (hi < seg_count))
                for i in np.flatnonzero(edge):
                    s[i], d[i], _ = self.path.project(pts[i])
                self._hint_s = float(np.median(s))
                return s, d
        s, d, _ = self._project_range(pts, 0, seg_count)
        self._hint_s = float(np.median(s))
        return s, d

    def _project_range(
        self, pts: np.ndarray, lo: int, hi: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        path = self.path
        a = path.points[lo:hi]  # (M, 2)
        seg = path.seg[lo:hi]
        seg_len = path.seg_len[lo:hi]
        m = hi - lo
        rel = pts[:, None, :] - a[None, :, :]
        t = np.einsum("nmd,md->nm", rel, seg) / (seg_len**2)[None, :]
        tc = np.clip(t, 0.0, 1.0)
        if m == 1 and lo == 0 and hi == len(path.seg_len):
            tc[:, 0] = t[:, 0]
        else:
            if lo == 0:
                tc[:, 0] = np.minimum(t[:, 0], 1.0)
            if hi == len(path.seg_len):
                tc[:, -1] = np.maximum(t[:, -1], 0.0)
        proj = a[None, :, :] + tc[..., None] * seg[None, :, :]
        diff = pts[:, None, :] - proj
        dist2 = np.einsum("nmd,nmd->nm", diff, diff)
        j = np.argmin(dist2, axis=1)
        rows = np.arange(len(pts))
        s = path.s_start[lo:hi][j] + tc[rows, j] * seg_len[j]
        dirj = path.seg_dir[lo:hi][j]
        dj = diff[rows, j]
        d = dirj[:, 0] * dj[:, 1] - dirj[:, 1] * dj[:, 0]
        return s, d, j + lo

    def set_hint(self, s: float | None) -> None:
        self._hint_s = s

    def heading_at(self, s: np.ndarray) -> np.ndarray:
        return np.interp(np.asarray(s, dtype=np.float64), self.s, self.heading)

    def curvature_at(self, s: np.ndarray) -> np.ndarray:
        return np.interp(np.asarray(s, dtype=np.float64), self.s, self.curvature)

    def position(self, s: np.ndarray) -> np.ndarray:
        s = np.asarray(s, dtype=np.float64)
        x = np.interp(s, self.s, self.xy[:, 0])
        y = np.interp(s, self.s, self.xy[:, 1])
        before = s < 0.0
        after = s > self.length
        if np.any(before):
            x = np.where(before, self.xy[0, 0] + s * np.cos(self.heading[0]), x)
            y = np.where(before, self.xy[0, 1] + s * np.sin(self.heading[0]), y)
        if np.any(after):
            ds = s - self.length
            x = np.where(after, self.xy[-1, 0] + ds * np.cos(self.heading[-1]), x)
            y = np.where(after, self.xy[-1, 1] + ds * np.sin(self.heading[-1]), y)
        return np.stack([x, y], axis=-1)

    def to_cartesian(self, s: np.ndarray, d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Convert Frenet arrays ``(s, d)`` to cartesian points and the route heading there."""
        s = np.asarray(s, dtype=np.float64)
        d = np.asarray(d, dtype=np.float64)
        base = self.position(s)
        h = self.heading_at(s)
        normal = np.stack([-np.sin(h), np.cos(h)], axis=-1)
        return base + d[..., None] * normal, h

    def max_abs_curvature_ahead(self, s0: float, distance: float) -> float:
        lo = int(np.clip(np.searchsorted(self.s, s0), 0, len(self.s) - 1))
        hi = int(np.clip(np.searchsorted(self.s, s0 + distance), 0, len(self.s)))
        if hi <= lo:
            return float(abs(self.curvature[lo]))
        return float(np.max(np.abs(self.curvature[lo : hi + 1])))


def build_route(scenario: Scenario, extend: bool = True) -> tuple[RouteCenterline, str]:
    """Route centerline for the ego from the lane graph and the logged AV path."""
    ego = scenario.ego
    try:
        ref, label = build_route_centerline(scenario.map, ego.xy, ego.heading)
        pts = extend_route(ref.points) if extend else ref.points
    except ValueError:
        # The logged AV path has fewer than two distinct points.
        pts = np.zeros((0, 2))
        label = "logged_path"
    if len(_dedupe(pts)) < 2:
        # The AV never moved and no lane route was found: use a straight line along its heading.
        t = min(49, len(ego.xy) - 1)
        origin = np.asarray(ego.xy[t], dtype=np.float64)
        direction = np.array([math.cos(float(ego.heading[t])), math.sin(float(ego.heading[t]))])
        pts = np.vstack([origin - 20.0 * direction, origin + ROUTE_EXTENSION_M * direction])
        label = "stationary_heading"
    return RouteCenterline(pts), label
