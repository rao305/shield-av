"""Render side-by-side animated closed-loop BEV GIFs from the curated viewer replays.

Usage:
    .venv/bin/python scripts/make_gifs.py

Reads the curated held-out test replays in viewer/data/ and writes
docs/figures/replay_collision_avoided.gif and docs/figures/replay_offroad_prevented.gif.
Each GIF plays Pure Learned (left) against Learned + Safety Shield (right) at 10 fps,
with a short pause on the final frame before looping.
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch, Polygon
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
START_TIMESTEP = 49
NUM_STEPS = 60
FPS = 10
END_PAUSE_MS = 1200
LOOKAHEAD_STEPS = 15

AGENT_COLORS = {
    "vehicle": "#64748b",
    "bus": "#52627a",
    "pedestrian": "#db2777",
    "cyclist": "#65a30d",
    "motorcyclist": "#65a30d",
    "riderless_bicycle": "#65a30d",
    "static": "#94a3b8",
    "construction": "#ea580c",
}

GIFS = [
    {
        "replay": "01_collision_avoided_lead_0300c983.json",
        "out": "replay_collision_avoided.gif",
        "title": "Scenario 01: lead vehicle ahead (Miami)",
    },
    {
        "replay": "04_off_road_avoided_00351569.json",
        "out": "replay_offroad_prevented.gif",
        "title": "Scenario 04: off-road departure (Washington, DC)",
    },
]

plt.rcParams.update({"font.family": "DejaVu Sans"})


def box_corners(x: float, y: float, heading: float, length: float, width: float) -> np.ndarray:
    c, s = np.cos(heading), np.sin(heading)
    hl, hw = length / 2, width / 2
    local = np.array([[hl, hw], [hl, -hw], [-hl, -hw], [-hl, hw]])
    return local @ np.array([[c, -s], [s, c]]).T + np.array([x, y])


def event_step(metrics: dict) -> tuple[int | None, str | None]:
    """Return the rollout index and label of the first failure for a planner."""
    events = []
    if metrics["collision"] and metrics["collision_step"] is not None:
        label = "PASSIVE COLLISION" if metrics["collision_passive"] else "COLLISION"
        events.append((metrics["collision_step"] - START_TIMESTEP, label))
    if metrics["off_road"] and metrics["off_road_step"] is not None:
        events.append((metrics["off_road_step"] - START_TIMESTEP, "OFF-ROAD"))
    if not events:
        return None, None
    return min(events)


def fixed_window(replay: dict, aspect: float, pad: float = 7.0):
    """Fixed camera bounds covering both ego rollouts, expanded to the panel aspect."""
    xs, ys = [], []
    for name in ("pure_learned", "learned_plus_shield"):
        ego = replay["planners"][name]["ego"]
        xs += ego["x"]
        ys += ego["y"]
    minx, maxx = min(xs) - pad, max(xs) + pad
    miny, maxy = min(ys) - pad, max(ys) + pad
    w, h = maxx - minx, maxy - miny
    if w / h < aspect:
        extra = (h * aspect - w) / 2
        minx, maxx = minx - extra, maxx + extra
    else:
        extra = (w / aspect - h) / 2
        miny, maxy = miny - extra, maxy + extra
    return minx, maxx, miny, maxy


def draw_panel(ax, replay: dict, planner: str, k: int, bounds) -> None:
    m = replay["map"]
    p = replay["planners"][planner]
    ego = p["ego"]
    base_color = "#2563eb" if planner == "pure_learned" else "#059669"

    for area in m["drivable_areas"]:
        ax.add_patch(
            Polygon(area, closed=True, facecolor="#e2e8f0", edgecolor="#94a3b8", lw=1.0, zorder=1)
        )
    for cw in m.get("pedestrian_crossings", []):
        ax.add_patch(
            Polygon(cw, closed=True, facecolor="#f8fafc", edgecolor="#cbd5e1", lw=0.6, zorder=2)
        )
    for boundary in m.get("lane_boundaries", []):
        xy = np.asarray(boundary)
        ax.plot(xy[:, 0], xy[:, 1], color="#cbd5e1", lw=0.7, zorder=2)
    for lane in m["lane_centerlines"]:
        xy = np.asarray(lane["xy"])
        ax.plot(xy[:, 0], xy[:, 1], color="#94a3b8", lw=0.8, ls=(0, (3, 3)), zorder=2)
    logged = replay["logged_av"]
    ax.plot(
        logged["x"][START_TIMESTEP:],
        logged["y"][START_TIMESTEP:],
        color="#0891b2",
        lw=1.6,
        alpha=0.8,
        zorder=3,
    )

    tracks = {t["id"]: t for t in replay["agent_tracks"]}
    for aid, x, y, heading, _flag in p["agents"][k]:
        t = tracks.get(aid, {"type": "vehicle", "length": 4.7, "width": 2.0})
        ax.add_patch(
            Polygon(
                box_corners(x, y, heading, t["length"], t["width"]),
                closed=True,
                facecolor=AGENT_COLORS.get(t["type"], "#64748b"),
                edgecolor="#1e293b",
                lw=0.7,
                alpha=0.92,
                zorder=4,
            )
        )
        if t["type"] != "pedestrian":
            fx = x + np.cos(heading) * t["length"] / 2
            fy = y + np.sin(heading) * t["length"] / 2
            ax.plot([x, fx], [y, fy], color="#f8fafc", lw=1.0, zorder=5)

    # Travelled path, with shield interventions highlighted in amber (violet for MRM).
    ax.plot(ego["x"][: k + 1], ego["y"][: k + 1], color=base_color, lw=2.8, zorder=6)
    if "shield" in p:
        sh = p["shield"]
        for j in range(1, k + 1):
            if sh["intervened"][j - 1]:
                mrm = sh["fallback_mode"][j - 1] == "mrm_emergency_brake"
                ax.plot(
                    ego["x"][j - 1 : j + 1],
                    ego["y"][j - 1 : j + 1],
                    color="#7c3aed" if mrm else "#d97706",
                    lw=4.6,
                    solid_capstyle="round",
                    alpha=0.95,
                    zorder=6,
                )

    hit_k, hit_label = event_step(p["metrics"])
    failed = hit_k is not None and k >= hit_k

    # Short-horizon planned trajectory: the executed rollout over the next 1.5 s.
    end = min(NUM_STEPS, k + LOOKAHEAD_STEPS)
    if end > k and not failed:
        ax.plot(
            ego["x"][k : end + 1],
            ego["y"][k : end + 1],
            color=base_color,
            lw=2.0,
            ls=(0, (1.5, 1.8)),
            alpha=0.9,
            zorder=7,
        )
        ax.scatter(
            ego["x"][k + 1 : end + 1 : 5],
            ego["y"][k + 1 : end + 1 : 5],
            s=14,
            color=base_color,
            zorder=7,
        )

    L, W = replay["ego_length"], replay["ego_width"]
    intervening = "shield" in p and k >= 1 and bool(p["shield"]["intervened"][k - 1])
    ego_fill = "#dc2626" if failed else base_color
    ego_edge = "#d97706" if (intervening and not failed) else "#0f172a"
    ax.add_patch(
        Polygon(
            box_corners(ego["x"][k], ego["y"][k], ego["heading"][k], L, W),
            closed=True,
            facecolor=ego_fill,
            edgecolor=ego_edge,
            lw=2.6 if (intervening and not failed) else 1.1,
            zorder=8,
        )
    )
    hx = ego["x"][k] + np.cos(ego["heading"][k]) * L / 2
    hy = ego["y"][k] + np.sin(ego["heading"][k]) * L / 2
    ax.plot([ego["x"][k], hx], [ego["y"][k], hy], color="white", lw=1.6, zorder=9)

    if failed:
        mx, my = ego["x"][hit_k], ego["y"][hit_k]
        ax.scatter([mx], [my], marker="x", s=300, color="#dc2626", lw=3.6, zorder=10)
        span_x, span_y = bounds[1] - bounds[0], bounds[3] - bounds[2]
        # Put the callout on whichever side of the marker has more room.
        to_right = (mx - bounds[0]) < 0.5 * span_x
        near_top = (my - bounds[2]) > 0.78 * span_y
        label = f"{hit_label.title()} @ {hit_k * 0.1:.1f} s"
        ax.annotate(
            label,
            (mx, my),
            xytext=(14 if to_right else -14, -16 if near_top else 14),
            textcoords="offset points",
            ha="left" if to_right else "right",
            va="top" if near_top else "bottom",
            fontsize=10.5,
            fontweight="bold",
            color="white",
            bbox={"boxstyle": "round,pad=0.28", "fc": "#dc2626", "ec": "none"},
            zorder=12,
        )

    ax.set_xlim(bounds[0], bounds[1])
    ax.set_ylim(bounds[2], bounds[3])
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("#dc2626" if failed else "#cbd5e1")
        spine.set_linewidth(2.4 if failed else 1.0)

    # Scale bar.
    span_x, span_y = bounds[1] - bounds[0], bounds[3] - bounds[2]
    x0 = bounds[0] + 0.05 * span_x
    y0 = bounds[2] + 0.045 * span_y
    ax.plot([x0, x0 + 10], [y0, y0], color="#0f172a", lw=2.2, zorder=11)
    ax.text(x0 + 5, y0 + 0.014 * span_y, "10 m", ha="center", fontsize=9, zorder=11)


def status_for(replay: dict, planner: str, k: int) -> tuple[str, str]:
    p = replay["planners"][planner]
    hit_k, hit_label = event_step(p["metrics"])
    if hit_k is not None and k >= hit_k:
        return hit_label, "#dc2626"
    if "shield" in p and k >= 1 and p["shield"]["intervened"][k - 1]:
        if p["shield"]["fallback_mode"][k - 1] == "mrm_emergency_brake":
            return "SHIELD MRM BRAKE", "#7c3aed"
        return "SHIELD ACTIVE", "#d97706"
    return "CLEAR", "#059669"


def pill(fig, x: float, y: float, text: str, color: str, w: float = 0.15) -> None:
    h = 0.046
    fig.patches.append(
        FancyBboxPatch(
            (x - w / 2, y - h / 2),
            w,
            h,
            boxstyle="round,pad=0.004,rounding_size=0.012",
            transform=fig.transFigure,
            facecolor=color,
            edgecolor="none",
            zorder=20,
        )
    )
    fig.text(
        x,
        y,
        text,
        ha="center",
        va="center",
        fontsize=11,
        fontweight="bold",
        color="white",
        zorder=21,
    )


def hud(fig, x: float, y: float, text: str) -> None:
    fig.text(
        x,
        y,
        text,
        ha="left",
        va="center",
        fontsize=11,
        color="#0f172a",
        family="DejaVu Sans Mono",
        bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": "#cbd5e1", "alpha": 0.92},
        zorder=21,
    )


def render_frame(replay: dict, k: int, title: str) -> Image.Image:
    fig = plt.figure(figsize=(12.8, 7.0), dpi=100)
    fig.patch.set_facecolor("white")
    fig.text(
        0.5,
        0.965,
        f"Closed-loop replay, held-out Argoverse 2 test  |  {title}",
        ha="center",
        va="center",
        fontsize=13.5,
        fontweight="bold",
        color="#0f172a",
    )
    panels = [
        ("pure_learned", "Pure Learned", 0.035),
        ("learned_plus_shield", "Learned + Safety Shield", 0.515),
    ]
    pw, ph = 0.45, 0.79
    bottom = 0.085
    aspect = (pw * 12.8) / (ph * 7.0)
    bounds = fixed_window(replay, aspect)
    for planner, label, left in panels:
        ax = fig.add_axes([left, bottom, pw, ph])
        draw_panel(ax, replay, planner, k, bounds)
        cx = left + pw / 2
        fig.text(
            cx,
            0.905,
            label,
            ha="center",
            va="center",
            fontsize=14,
            fontweight="bold",
            color="#0f172a",
        )
        speed = replay["planners"][planner]["series"]["speed_m_s"][k]
        hud(fig, left + 0.012, bottom + ph - 0.04, f"t = {k * 0.1:3.1f} s   {speed:4.1f} m/s")
        text, color = status_for(replay, planner, k)
        pill(fig, left + pw - 0.012 - 0.085, bottom + ph - 0.04, text, color, w=0.17)

    handles = [
        Patch(facecolor="#e2e8f0", edgecolor="#94a3b8", label="Drivable area"),
        Line2D([], [], color="#0891b2", lw=1.6, label="Logged AV route"),
        Patch(facecolor="#64748b", edgecolor="#1e293b", label="Traffic"),
        Line2D([], [], color="#2563eb", lw=2.8, label="Pure learned ego"),
        Line2D([], [], color="#059669", lw=2.8, label="Shielded ego"),
        Line2D([], [], color="#334155", lw=2.0, ls=(0, (1.5, 1.8)), label="Next 1.5 s path"),
        Line2D([], [], color="#d97706", lw=4.6, label="Shield intervention"),
        Line2D(
            [], [], color="#dc2626", marker="x", lw=0, ms=9, mew=2.6, label="Collision / off-road"
        ),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=8, fontsize=9.5, bbox_to_anchor=(0.5, 0.0))
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def save_gif(frames: list[Image.Image], out: Path, colors: int = 128) -> None:
    # One shared palette built from frames spread across the clip keeps colours stable.
    picks = frames[:: max(1, len(frames) // 12)] + [frames[-1]]
    w, h = frames[0].size
    montage = Image.new("RGB", (w, h * len(picks)))
    for i, f in enumerate(picks):
        montage.paste(f, (0, i * h))
    palette = montage.quantize(colors=colors, method=Image.Quantize.MEDIANCUT)
    quant = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    durations = [int(1000 / FPS)] * (len(quant) - 1) + [END_PAUSE_MS]
    quant[0].save(
        out,
        save_all=True,
        append_images=quant[1:],
        duration=durations,
        loop=0,
        optimize=True,
        disposal=1,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--viewer-data", type=Path, default=ROOT / "viewer" / "data")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "docs" / "figures")
    parser.add_argument("--frames-dir", type=Path, default=None, help="also save PNG frames here")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for spec in GIFS:
        replay = json.loads((args.viewer_data / spec["replay"]).read_text())
        frames = [render_frame(replay, k, spec["title"]) for k in range(NUM_STEPS + 1)]
        if args.frames_dir:
            args.frames_dir.mkdir(parents=True, exist_ok=True)
            for k, f in enumerate(frames):
                f.save(args.frames_dir / f"{Path(spec['out']).stem}_{k:02d}.png")
        out = args.out_dir / spec["out"]
        save_gif(frames, out)
        print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB, {len(frames)} frames)")


if __name__ == "__main__":
    main()
