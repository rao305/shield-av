"""Planar geometry: oriented boxes, drivable-area checks, and Frenet projection."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import shapely
from shapely.geometry import Polygon
from shapely.ops import unary_union

from shield_plan.data.schema import ScenarioMap

EGO_LENGTH = 4.877
EGO_WIDTH = 1.967

# Fixed box sizes from section 1 of docs/protocol.md. "background" tracks are ignored.
OBJECT_SIZES: dict[str, tuple[float, float]] = {
    "vehicle": (4.7, 2.0),
    "unknown": (4.7, 2.0),
    "bus": (12.0, 2.6),
    "cyclist": (1.8, 0.7),
    "motorcyclist": (1.8, 0.7),
    "riderless_bicycle": (1.8, 0.7),
    "pedestrian": (0.7, 0.7),
    "static": (1.0, 1.0),
    "construction": (1.0, 1.0),
}

DRIVABLE_TOLERANCE = 0.25


def object_size(object_type: str) -> tuple[float, float]:
    return OBJECT_SIZES.get(object_type, (4.7, 2.0))


@dataclass(frozen=True)
class Box:
    """Oriented bounding box with its position at the box center."""

    x: float
    y: float
    heading: float
    length: float
    width: float

    def corners(self) -> np.ndarray:
        return box_corners(
            np.array([[self.x, self.y]]), [self.heading], [self.length], [self.width]
        )[0]

    def polygon(self) -> Polygon:
        return Polygon(self.corners())


def box_corners(
    centers: np.ndarray, headings: np.ndarray, lengths: np.ndarray, widths: np.ndarray
) -> np.ndarray:
    """Corners of N boxes as an (N, 4, 2) array, counter-clockwise from the front left."""
    centers = np.asarray(centers, dtype=np.float64).reshape(-1, 2)
    headings = np.asarray(headings, dtype=np.float64).reshape(-1)
    hl = 0.5 * np.asarray(lengths, dtype=np.float64).reshape(-1)
    hw = 0.5 * np.asarray(widths, dtype=np.float64).reshape(-1)
    local = np.stack(
        [
            np.stack([hl, hw], axis=1),
            np.stack([hl, -hw], axis=1),
            np.stack([-hl, -hw], axis=1),
            np.stack([-hl, hw], axis=1),
        ],
        axis=1,
    )  # (N, 4, 2)
    c = np.cos(headings)[:, None]
    s = np.sin(headings)[:, None]
    lx = local[..., 0]
    ly = local[..., 1]
    out = np.empty_like(local)
    out[..., 0] = centers[:, None, 0] + c * lx - s * ly
    out[..., 1] = centers[:, None, 1] + s * lx + c * ly
    return out


def sat_signed_distance(
    corners_a: np.ndarray,
    corners_b: np.ndarray,
    headings_a: np.ndarray,
    headings_b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Separating-axis test between pairs of boxes.

    ``corners_a`` is (N, 4, 2) or (4, 2) and ``corners_b`` is (N, 4, 2).
    Returns ``(overlap, separation)`` where ``overlap`` is True when the boxes intersect
    (touching counts) and ``separation`` is the largest gap over the four candidate axes.
    A negative separation is the penetration depth along the least-overlapping axis. The
    separation is exact for the overlap decision but is only a lower bound on the Euclidean
    distance between disjoint boxes; use :func:`box_distance` for the exact distance.
    """
    a = np.asarray(corners_a, dtype=np.float64).reshape(-1, 4, 2)
    b = np.asarray(corners_b, dtype=np.float64).reshape(-1, 4, 2)
    if len(a) == 1 and len(b) > 1:
        a = np.repeat(a, len(b), axis=0)
    ha = np.asarray(headings_a, dtype=np.float64).reshape(-1)
    hb = np.asarray(headings_b, dtype=np.float64).reshape(-1)
    if len(ha) == 1 and len(hb) > 1:
        ha = np.repeat(ha, len(hb))
    axes = np.concatenate(
        [
            np.stack([np.cos(ha), np.sin(ha)], axis=1)[:, None],
            np.stack([-np.sin(ha), np.cos(ha)], axis=1)[:, None],
            np.stack([np.cos(hb), np.sin(hb)], axis=1)[:, None],
            np.stack([-np.sin(hb), np.cos(hb)], axis=1)[:, None],
        ],
        axis=1,
    )  # (N, 4, 2)
    pa = np.einsum("nkd,ncd->nkc", axes, a)
    pb = np.einsum("nkd,ncd->nkc", axes, b)
    gap = np.maximum(pa.min(axis=2), pb.min(axis=2)) * 0.0
    gap = np.maximum(pb.min(axis=2) - pa.max(axis=2), pa.min(axis=2) - pb.max(axis=2))
    separation = gap.max(axis=1)
    overlap = separation <= 1e-9
    return overlap, separation


def _points_to_segments_distance(points: np.ndarray, seg_a: np.ndarray, seg_b: np.ndarray):
    """Distance from points (M, 2) to segments (M, 2), vectorized."""
    d = seg_b - seg_a
    denom = np.einsum("md,md->m", d, d)
    t = np.einsum("md,md->m", points - seg_a, d) / np.maximum(denom, 1e-12)
    t = np.clip(t, 0.0, 1.0)
    proj = seg_a + t[:, None] * d
    return np.linalg.norm(points - proj, axis=1)


def box_distance(corners_a: np.ndarray, corners_b: np.ndarray) -> np.ndarray:
    """Exact Euclidean distance between pairs of disjoint boxes, 0 when they touch or overlap."""
    a = np.asarray(corners_a, dtype=np.float64).reshape(-1, 4, 2)
    b = np.asarray(corners_b, dtype=np.float64).reshape(-1, 4, 2)
    if len(a) == 1 and len(b) > 1:
        a = np.repeat(a, len(b), axis=0)
    n = len(b)
    best = np.full(n, np.inf)
    for src, dst in ((a, b), (b, a)):
        for i in range(4):
            p = src[:, i]
            for j in range(4):
                dist = _points_to_segments_distance(p, dst[:, j], dst[:, (j + 1) % 4])
                best = np.minimum(best, dist)
    return best


def signed_box_distance(
    corners_a: np.ndarray,
    headings_a: np.ndarray,
    corners_b: np.ndarray,
    headings_b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Overlap flags and signed distances: positive when apart, negative penetration depth."""
    overlap, sep = sat_signed_distance(corners_a, corners_b, headings_a, headings_b)
    dist = box_distance(corners_a, corners_b)
    signed = np.where(overlap, np.minimum(sep, 0.0), dist)
    return overlap, signed


def boxes_overlap_scalar(box_a: Box, box_b: Box) -> bool:
    overlap, _ = sat_signed_distance(
        box_a.corners(), box_b.corners(), [box_a.heading], [box_b.heading]
    )
    return bool(overlap[0])


class DrivableAreaChecker:
    """Checks ego poses against the drivable area buffered by the protocol tolerance.

    ``D`` is the union of the scenario's drivable-area polygons buffered by 0.25 m. A pose is
    off-road when the ego center or any ego corner lies outside ``D`` (the boundary counts as
    inside). The union and its prepared geometry are built once per scenario.
    """

    def __init__(self, scenario_map: ScenarioMap, tolerance: float = DRIVABLE_TOLERANCE):
        union = unary_union([area.polygon() for area in scenario_map.drivable_areas])
        self.raw_union = union
        self.tolerance = tolerance
        self.area = union.buffer(tolerance) if tolerance > 0 else union
        shapely.prepare(self.area)
        self.boundary = self.area.boundary

    def points_inside(self, points: np.ndarray) -> np.ndarray:
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        geom = shapely.points(pts[:, 0], pts[:, 1])
        return np.asarray(shapely.covers(self.area, geom), dtype=bool)

    def signed_distance(self, points: np.ndarray) -> np.ndarray:
        """Signed distance to the boundary of ``D``: positive inside, negative outside."""
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        geom = shapely.points(pts[:, 0], pts[:, 1])
        dist = np.asarray(shapely.distance(self.boundary, geom), dtype=np.float64)
        inside = np.asarray(shapely.covers(self.area, geom), dtype=bool)
        return np.where(inside, dist, -dist)

    def ego_query(
        self,
        center: np.ndarray,
        heading: float,
        length: float = EGO_LENGTH,
        width: float = EGO_WIDTH,
    ) -> tuple[bool, float, np.ndarray]:
        """Return ``(off_road, max_outside_distance, signed_distances)`` for center + corners."""
        corners = box_corners(np.asarray(center).reshape(1, 2), [heading], [length], [width])[0]
        pts = np.vstack([np.asarray(center, dtype=np.float64).reshape(1, 2), corners])
        sd = self.signed_distance(pts)
        outside = -sd[sd < 0.0]
        max_out = float(outside.max()) if outside.size else 0.0
        return bool(outside.size > 0), max_out, sd

    def contains_point(self, x: float, y: float) -> bool:
        return bool(self.points_inside(np.array([[x, y]]))[0])


def _dedupe(points: np.ndarray, min_step: float = 1e-6) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(pts) < 2:
        return pts
    keep = np.ones(len(pts), dtype=bool)
    keep[1:] = np.linalg.norm(np.diff(pts, axis=0), axis=1) > min_step
    return pts[keep]


class ReferencePath:
    """Polyline with arc-length parametrization and Frenet projection.

    ``d`` is positive to the left of the path direction. Projection extrapolates beyond the
    first and last segments along their directions, so arc length can be negative or larger
    than the path length.
    """

    def __init__(self, points: np.ndarray):
        pts = _dedupe(points)
        if len(pts) < 2:
            raise ValueError("reference path needs at least two distinct points")
        self.points = pts
        seg = np.diff(pts, axis=0)
        self.seg = seg
        self.seg_len = np.linalg.norm(seg, axis=1)
        self.seg_dir = seg / self.seg_len[:, None]
        self.s_start = np.concatenate([[0.0], np.cumsum(self.seg_len)[:-1]])
        self.length = float(self.seg_len.sum())
        self.seg_heading = np.arctan2(seg[:, 1], seg[:, 0])

    def project(self, point: np.ndarray) -> tuple[float, float, int]:
        """Project one point. Returns ``(s, d, segment_index)``."""
        p = np.asarray(point, dtype=np.float64).reshape(2)
        rel = p - self.points[:-1]
        t = np.einsum("nd,nd->n", rel, self.seg) / (self.seg_len**2)
        n = len(self.seg_len)
        tc = np.clip(t, 0.0, 1.0)
        if n == 1:
            tc[0] = t[0]  # extrapolate on both sides
        else:
            tc[0] = min(t[0], 1.0)  # extrapolate before the start
            tc[-1] = max(t[-1], 0.0)  # extrapolate past the end
        proj = self.points[:-1] + tc[:, None] * self.seg
        diff = p - proj
        dist2 = np.einsum("nd,nd->n", diff, diff)
        i = int(np.argmin(dist2))
        s = float(self.s_start[i] + tc[i] * self.seg_len[i])
        d = float(self.seg_dir[i, 0] * diff[i, 1] - self.seg_dir[i, 1] * diff[i, 0])
        return s, d, i

    def project_many(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        out_s = np.empty(len(pts))
        out_d = np.empty(len(pts))
        for k, p in enumerate(pts):
            out_s[k], out_d[k], _ = self.project(p)
        return out_s, out_d

    def segment_at(self, s: float) -> int:
        return int(
            np.clip(np.searchsorted(self.s_start, s, side="right") - 1, 0, len(self.seg) - 1)
        )

    def to_cartesian(self, s: float, d: float) -> np.ndarray:
        i = self.segment_at(s)
        base = self.points[i] + (s - self.s_start[i]) * self.seg_dir[i]
        normal = np.array([-self.seg_dir[i, 1], self.seg_dir[i, 0]])
        return base + d * normal

    def heading_at(self, s: float) -> float:
        return float(self.seg_heading[self.segment_at(s)])

    def curvature_at(self, s: float) -> float:
        i = self.segment_at(s)
        n = len(self.seg_heading)
        if n < 2:
            return 0.0
        j = i + 1 if i + 1 < n else i - 1
        a, b = min(i, j), max(i, j)
        dh = float((self.seg_heading[b] - self.seg_heading[a] + math.pi) % (2 * math.pi) - math.pi)
        ds = 0.5 * (self.seg_len[a] + self.seg_len[b])
        return dh / ds if ds > 1e-9 else 0.0

    def position_at(self, s: float) -> np.ndarray:
        return self.to_cartesian(s, 0.0)


def _lane_heading(lane_points: np.ndarray) -> float:
    d = lane_points[-1] - lane_points[0]
    return math.atan2(d[1], d[0])


def build_route_centerline(
    scenario_map: ScenarioMap,
    logged_xy: np.ndarray,
    logged_heading: np.ndarray,
    start_t: int = 49,
    max_start_distance: float = 3.0,
) -> tuple[ReferencePath, str]:
    """Build an ego reference path from the lane graph, falling back to the logged AV path.

    The start lane is the vehicle lane whose centerline is closest to the logged AV at
    ``start_t`` among lanes aligned within 60 degrees of the AV heading. Successors are
    chained by picking, at each branch, the successor that stays closest to the logged AV
    path. If the lane graph gives no aligned lane near the AV, or the chain is shorter than
    the logged path ahead, the logged AV polyline is used instead. Returns the path and a
    label (``"lane_graph"`` or ``"logged_path"``).
    """
    logged_xy = np.asarray(logged_xy, dtype=np.float64)
    start = logged_xy[start_t]
    h0 = float(logged_heading[start_t])
    best_lane = None
    best_dist = math.inf
    for lane in scenario_map.lane_segments.values():
        if lane.lane_type != "VEHICLE" or len(lane.centerline) < 2:
            continue
        cl = _dedupe(lane.centerline)
        if len(cl) < 2:
            continue
        path = ReferencePath(cl)
        s, d, i = path.project(start)
        if s < -2.0 or s > path.length + 2.0:
            continue
        dh = abs(float((path.seg_heading[i] - h0 + math.pi) % (2 * math.pi) - math.pi))
        if dh > math.radians(60.0):
            continue
        if abs(d) < best_dist:
            best_dist = abs(d)
            best_lane = lane.lane_id

    logged_path = ReferencePath(logged_xy)
    if best_lane is None or best_dist > max_start_distance:
        return logged_path, "logged_path"

    future = logged_xy[start_t:]
    chain = [best_lane]
    visited = {best_lane}
    while True:
        lane = scenario_map.lane_segments[chain[-1]]
        succ = [s for s in lane.successors if s in scenario_map.lane_segments and s not in visited]
        if not succ:
            break
        if len(succ) == 1:
            nxt = succ[0]
        else:
            scores = []
            for sid in succ:
                cl = scenario_map.lane_segments[sid].centerline
                _, dd = logged_path.project_many(cl)
                scores.append(float(np.mean(np.abs(dd))))
            nxt = succ[int(np.argmin(scores))]
        chain.append(nxt)
        visited.add(nxt)
        if len(chain) > 200:
            break

    # Extend backwards through predecessors so the path covers the history too.
    back: list[int] = []
    cur = best_lane
    for _ in range(50):
        preds = [
            p
            for p in scenario_map.lane_segments[cur].predecessors
            if p in scenario_map.lane_segments and p not in visited
        ]
        if not preds:
            break
        cur = preds[0]
        back.append(cur)
        visited.add(cur)
    lane_ids = back[::-1] + chain
    pts = np.vstack([_dedupe(scenario_map.lane_segments[i].centerline) for i in lane_ids])
    try:
        lane_ref = ReferencePath(pts)
    except ValueError:
        return logged_path, "logged_path"
    s_start, _, _ = lane_ref.project(start)
    s_future, d_future = lane_ref.project_many(future)
    covers_future = s_future.max() <= lane_ref.length + 1.0
    stays_close = float(np.mean(np.abs(d_future))) < 3.0
    if not covers_future or not stays_close or lane_ref.length - s_start < 5.0:
        return logged_path, "logged_path"
    return lane_ref, "lane_graph"


__all__ = [
    "Box",
    "DrivableAreaChecker",
    "ReferencePath",
    "box_corners",
    "build_route_centerline",
    "signed_box_distance",
]
