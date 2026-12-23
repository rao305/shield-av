"""Generate the report figures from the CP3 benchmark, latency, and replay files.

Usage:
    .venv/bin/python scripts/generate_figures.py

Reads results/cp3/benchmark_test_2000.json, results/cp3/per_scenario_test_2000.jsonl,
results/cp3/latency_single_process.json, and the curated replays in viewer/data/.
Writes docs/figures/bev_side_by_side.png, docs/figures/benchmark_and_ablations.png, and
docs/figures/latency_profile.png.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon

from shield_plan.sim.metrics import bootstrap_ci

ROOT = Path(__file__).resolve().parents[1]
START_TIMESTEP = 49

PLANNER_LABELS = {
    "constant_velocity": "Constant\nVelocity",
    "rule_based": "Rule-Based",
    "pure_learned": "Pure\nLearned",
    "learned_plus_shield": "Learned\n+ Shield",
    "log_replay_ego": "Logged\nHuman AV",
}
CORE = list(PLANNER_LABELS)

ABLATION_LABELS = {
    "learned_plus_shield": "Full Shield",
    "shield_no_collision": "No Collision\nCheck",
    "shield_no_drivable": "No Drivable\nCheck",
    "shield_mrm_only": "MRM-Only\n(No Lattice)",
    "shield_no_kinematic": "No Kinematic\nCheck",
}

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

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#475569",
        "axes.labelcolor": "#0f172a",
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "text.color": "#0f172a",
        "legend.frameon": False,
    }
)


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def pct(x: float) -> str:
    return f"{100 * x:.2f}%"


# ---------------------------------------------------------------------------------------------
# Figure 1: side-by-side BEV


def box_corners(x: float, y: float, heading: float, length: float, width: float) -> np.ndarray:
    c, s = np.cos(heading), np.sin(heading)
    hl, hw = length / 2, width / 2
    local = np.array([[hl, hw], [hl, -hw], [-hl, -hw], [-hl, hw]])
    rot = np.array([[c, -s], [s, c]])
    return local @ rot.T + np.array([x, y])


def outcome_text(m: dict) -> tuple[str, str]:
    parts = []
    if m["collision"]:
        t = (m["collision_step"] - START_TIMESTEP) * 0.1
        parts.append(f"{'Passive' if m['collision_passive'] else 'At-fault'} collision @ {t:.1f} s")
    if m["off_road"]:
        t = (m["off_road_step"] - START_TIMESTEP) * 0.1
        parts.append(f"Off-road @ {t:.1f} s")
    if not parts:
        parts.append("No collision, on road")
    color = "#b91c1c" if (m["collision"] or m["off_road"]) else "#047857"
    parts.append(f"progress {m['route_progress_clipped']:.2f}")
    return "  |  ".join(parts), color


def critical_step(replay: dict) -> int:
    pure = replay["planners"]["pure_learned"]["metrics"]
    steps = [s for s in (pure["collision_step"], pure["off_road_step"]) if s is not None]
    if not steps:
        return 60
    return min(steps) - START_TIMESTEP


def draw_bev(ax, replay: dict, planner: str, title: str, k: int, bounds) -> None:
    m = replay["map"]
    for area in m["drivable_areas"]:
        ax.add_patch(
            Polygon(area, closed=True, facecolor="#e2e8f0", edgecolor="#94a3b8", lw=0.8, zorder=1)
        )
    for cw in m["pedestrian_crossings"]:
        ax.add_patch(
            Polygon(cw, closed=True, facecolor="#f8fafc", edgecolor="#cbd5e1", lw=0.5, zorder=2)
        )
    for lane in m["lane_centerlines"]:
        xy = np.asarray(lane["xy"])
        ax.plot(xy[:, 0], xy[:, 1], color="#94a3b8", lw=0.6, ls=(0, (3, 3)), zorder=2)
    logged = replay["logged_av"]
    ax.plot(
        logged["x"][START_TIMESTEP:],
        logged["y"][START_TIMESTEP:],
        color="#0891b2",
        lw=1.6,
        alpha=0.85,
        zorder=3,
    )

    p = replay["planners"][planner]
    tracks = {t["id"]: t for t in replay["agent_tracks"]}
    for aid, x, y, heading, _reactive in p["agents"][k]:
        t = tracks.get(aid, {"type": "vehicle", "length": 4.7, "width": 2.0})
        corners = box_corners(x, y, heading, t["length"], t["width"])
        ax.add_patch(
            Polygon(
                corners,
                closed=True,
                facecolor=AGENT_COLORS.get(t["type"], "#64748b"),
                edgecolor="#334155",
                lw=0.6,
                alpha=0.9,
                zorder=4,
            )
        )
        fx, fy = x + np.cos(heading) * t["length"] / 2, y + np.sin(heading) * t["width"] * 0
        ax.plot([x, fx], [y, fy], color="#f8fafc", lw=0.8, zorder=5)

    ego = p["ego"]
    L, W = replay["ego_length"], replay["ego_width"]
    color = "#2563eb" if planner == "pure_learned" else "#059669"
    # Full rollout path, drawn after the current step as a thin continuation.
    ax.plot(ego["x"][k:], ego["y"][k:], color=color, lw=1.2, ls=(0, (2, 2)), alpha=0.7, zorder=6)
    if "shield" in p:
        sh = p["shield"]
        for j in range(1, 61):
            if sh["intervened"][j - 1]:
                ax.plot(
                    ego["x"][j - 1 : j + 1],
                    ego["y"][j - 1 : j + 1],
                    color="#d97706"
                    if sh["fallback_mode"][j - 1] != "mrm_emergency_brake"
                    else "#7c3aed",
                    lw=4.0,
                    solid_capstyle="round",
                    zorder=6,
                    alpha=0.9,
                )
    ax.plot(ego["x"][: k + 1], ego["y"][: k + 1], color=color, lw=2.4, zorder=7)
    # Ghost poses every second along the path.
    for j in range(0, 61, 10):
        corners = box_corners(ego["x"][j], ego["y"][j], ego["heading"][j], L, W)
        ax.add_patch(
            Polygon(
                corners,
                closed=True,
                facecolor="none",
                edgecolor=color,
                lw=0.7,
                alpha=0.45,
                zorder=6,
            )
        )

    metrics = p["metrics"]
    hit_steps = []
    if metrics["collision"]:
        hit_steps.append((metrics["collision_step"] - START_TIMESTEP, "Collision"))
    if metrics["off_road"]:
        hit_steps.append((metrics["off_road_step"] - START_TIMESTEP, "Off-road"))
    ego_color = "#dc2626" if any(s <= k for s, _ in hit_steps) else color
    corners = box_corners(ego["x"][k], ego["y"][k], ego["heading"][k], L, W)
    ax.add_patch(
        Polygon(corners, closed=True, facecolor=ego_color, edgecolor="#0f172a", lw=1.0, zorder=8)
    )
    hx = ego["x"][k] + np.cos(ego["heading"][k]) * L / 2
    hy = ego["y"][k] + np.sin(ego["heading"][k]) * L / 2
    ax.plot([ego["x"][k], hx], [ego["y"][k], hy], color="white", lw=1.4, zorder=9)

    for s, label in hit_steps:
        mx, my = ego["x"][s], ego["y"][s]
        ax.scatter([mx], [my], marker="x", s=150, color="#dc2626", lw=2.6, zorder=10)
        ax.annotate(
            f"{label} @ {s * 0.1:.1f} s",
            (mx, my),
            xytext=(12, 12),
            textcoords="offset points",
            fontsize=9.5,
            fontweight="bold",
            color="white",
            bbox={"boxstyle": "round,pad=0.25", "fc": "#dc2626", "ec": "none"},
            zorder=11,
        )

    badge, badge_color = outcome_text(metrics)
    ax.set_title(title, fontsize=12.5, fontweight="bold", pad=22)
    ax.text(
        0.5,
        1.012,
        badge,
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=9.5,
        color=badge_color,
        fontweight="bold",
    )
    ax.set_xlim(bounds[0], bounds[1])
    ax.set_ylim(bounds[2], bounds[3])
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#cbd5e1")
    # Scale bar.
    x0 = bounds[0] + 0.05 * (bounds[1] - bounds[0])
    y0 = bounds[2] + 0.04 * (bounds[3] - bounds[2])
    ax.plot([x0, x0 + 10], [y0, y0], color="#0f172a", lw=2)
    ax.text(x0 + 5, y0 + 0.012 * (bounds[3] - bounds[2]), "10 m", ha="center", fontsize=8.5)


def view_bounds(replay: dict, aspect: float):
    xs, ys = [], []
    for name in ("pure_learned", "learned_plus_shield"):
        ego = replay["planners"][name]["ego"]
        xs += ego["x"]
        ys += ego["y"]
    pad = 8.0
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


def figure_bev(viewer_data: Path, out: Path) -> None:
    rows = [
        ("01_collision_avoided_lead_0300c983.json", "Scenario 01: lead vehicle ahead (Miami)"),
        ("04_off_road_avoided_00351569.json", "Scenario 04: off-road departure (Washington, DC)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 13.2))
    fig.subplots_adjust(left=0.07, right=0.98, top=0.92, bottom=0.07, wspace=0.06, hspace=0.2)
    aspect = 0.78
    for r, (fname, row_label) in enumerate(rows):
        replay = load_json(viewer_data / fname)
        k = critical_step(replay)
        bounds = view_bounds(replay, aspect)
        for c, planner in enumerate(("pure_learned", "learned_plus_shield")):
            title = "Pure Learned" if planner == "pure_learned" else "Learned + Safety Shield"
            draw_bev(axes[r, c], replay, planner, title, k, bounds)
            axes[r, c].text(
                0.02,
                0.985,
                f"t = {k * 0.1:.1f} s",
                transform=axes[r, c].transAxes,
                va="top",
                fontsize=9.5,
                color="#334155",
                bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "#cbd5e1", "alpha": 0.9},
            )
        axes[r, 0].set_ylabel(row_label, fontsize=12, fontweight="bold", labelpad=10)
    handles = [
        Patch(facecolor="#e2e8f0", edgecolor="#94a3b8", label="Drivable area"),
        Line2D([], [], color="#0891b2", lw=1.6, label="Logged AV route"),
        Patch(facecolor="#64748b", edgecolor="#334155", label="Traffic at shown time"),
        Line2D([], [], color="#2563eb", lw=2.4, label="Pure learned ego path"),
        Line2D([], [], color="#059669", lw=2.4, label="Shielded ego path"),
        Line2D([], [], color="#d97706", lw=4.0, label="Shield intervention"),
        Line2D(
            [], [], color="#dc2626", marker="x", lw=0, ms=9, mew=2.4, label="Collision / off-road"
        ),
    ]
    fig.legend(
        handles=handles, loc="lower center", ncol=4, fontsize=9.5, bbox_to_anchor=(0.52, 0.005)
    )
    fig.suptitle(
        "Closed-loop rollouts on held-out Argoverse 2 test scenarios (log-replay traffic)",
        fontsize=14,
        fontweight="bold",
        y=0.975,
    )
    fig.savefig(out, dpi=220)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
# Figure 2: benchmark and ablations


def per_scenario_ci(rows_path: Path) -> dict:
    groups: dict[tuple[str, str], list[dict]] = {}
    with rows_path.open() as f:
        for line in f:
            r = json.loads(line)
            groups.setdefault((r["traffic_mode"], r["planner"]), []).append(r)
    out = {}
    for key, rows in groups.items():
        at_fault = np.array([float(r["at_fault_collision"]) for r in rows])
        moving = np.array([r["route_progress_clipped"] for r in rows if r["moving_reference"]])
        out[key] = {
            "at_fault_ci95": bootstrap_ci(at_fault),
            "progress_ci95": bootstrap_ci(moving),
        }
    return out


def err(value: float, ci) -> list[list[float]]:
    return [[max(0.0, value - ci[0])], [max(0.0, ci[1] - value)]]


def figure_benchmark(bench: dict, rows_path: Path, out: Path) -> None:
    res = bench["results"]
    cis = per_scenario_ci(rows_path)
    fig, (ax_l, ax_r) = plt.subplots(
        1, 2, figsize=(16.5, 6.4), gridspec_kw={"width_ratios": [1.25, 1.0]}
    )
    fig.subplots_adjust(left=0.045, right=0.955, top=0.86, bottom=0.2, wspace=0.32)

    metrics = [
        ("collision_rate", "Collision", "#dc2626"),
        ("at_fault_collision_rate", "At-fault collision", "#f97316"),
        ("off_road_rate", "Off-road", "#7c3aed"),
    ]
    n_groups = len(metrics) + 1
    width = 0.15
    for gi, (key, _label, color) in enumerate(metrics):
        for pi, planner in enumerate(CORE):
            v = res["log_replay"][planner][key]
            xpos = gi + (pi - 2) * width
            ci = (
                res["log_replay"][planner][f"{key}_ci95"]
                if key != "at_fault_collision_rate"
                else cis[("log_replay", planner)]["at_fault_ci95"]
            )
            ax_l.bar(
                xpos,
                100 * v,
                width * 0.92,
                color=color,
                alpha=0.35 + 0.16 * pi,
                edgecolor="#1e293b",
                lw=0.5,
                yerr=np.array(err(v, ci)) * 100,
                error_kw={"elinewidth": 0.8, "capsize": 2, "ecolor": "#334155"},
            )
            rv = res["reactive"][planner][key]
            ax_l.scatter(
                [xpos],
                [100 * rv],
                marker="D",
                s=22,
                color="white",
                edgecolor="#0f172a",
                lw=0.9,
                zorder=5,
            )
            ax_l.text(xpos, 100 * max(v, ci[1]) + 0.8, f"{100 * v:.1f}", ha="center", fontsize=7.6)
    ax_p = ax_l.twinx()
    gi = 3
    for pi, planner in enumerate(CORE):
        v = res["log_replay"][planner]["progress_moving_mean"]
        xpos = gi + (pi - 2) * width
        ci = cis[("log_replay", planner)]["progress_ci95"]
        ax_p.bar(
            xpos,
            v,
            width * 0.92,
            color="#0ea5e9",
            alpha=0.35 + 0.16 * pi,
            edgecolor="#1e293b",
            lw=0.5,
            yerr=err(v, ci),
            error_kw={"elinewidth": 0.8, "capsize": 2, "ecolor": "#334155"},
        )
        ax_p.scatter(
            [xpos],
            [res["reactive"][planner]["progress_moving_mean"]],
            marker="D",
            s=22,
            color="white",
            edgecolor="#0f172a",
            lw=0.9,
            zorder=5,
        )
        ax_p.text(xpos, ci[1] + 0.025, f"{v:.2f}", ha="center", fontsize=7.6)
    ax_p.set_ylim(0, 1.35)
    ax_p.set_ylabel("Route progress (moving references)")
    ax_p.spines["top"].set_visible(False)
    ax_l.set_ylim(0, 32)
    ax_l.set_ylabel("Rate (% of scenarios)")
    ax_l.set_xticks(range(n_groups))
    ax_l.set_xticklabels(["Collision rate", "At-fault collision rate", "Off-road rate", "Progress"])
    ax_l.set_xlim(-0.5, n_groups - 0.5)
    ax_l.set_title("Closed-loop safety and progress, 2,000 test scenarios", pad=10)
    shade = [0.35 + 0.16 * pi for pi in range(len(CORE))]
    handles = [
        Patch(
            facecolor="#475569",
            alpha=a,
            edgecolor="#1e293b",
            label=PLANNER_LABELS[p].replace("\n", " "),
        )
        for p, a in zip(CORE, shade, strict=True)
    ]
    handles.append(
        Line2D(
            [],
            [],
            marker="D",
            ls="",
            color="white",
            markeredgecolor="#0f172a",
            label="Reactive traffic",
        )
    )
    ax_l.legend(
        handles=handles,
        ncol=6,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.09),
        fontsize=9,
        columnspacing=1.2,
        handlelength=1.4,
    )
    ax_l.text(
        0.0,
        -0.2,
        "Bars: log-replay traffic. Diamonds: reactive traffic. Error bars: 95% bootstrap CI.",
        transform=ax_l.transAxes,
        fontsize=8.8,
        color="#475569",
    )

    # Right: ablations.
    names = list(ABLATION_LABELS)
    abl_metrics = [
        ("collision_rate", "Collision", "#dc2626"),
        ("off_road_rate", "Off-road", "#7c3aed"),
    ]
    xa = np.arange(len(names))
    w = 0.26
    for mi, (key, label, color) in enumerate(abl_metrics):
        for ni, name in enumerate(names):
            v = res["log_replay"][name][key]
            ci = res["log_replay"][name][f"{key}_ci95"]
            xpos = ni + (mi - 1) * w
            ax_r.bar(
                xpos,
                100 * v,
                w * 0.92,
                color=color,
                alpha=1.0 if name == "learned_plus_shield" else 0.7,
                edgecolor="#1e293b",
                lw=1.0 if name == "learned_plus_shield" else 0.5,
                yerr=np.array(err(v, ci)) * 100,
                error_kw={"elinewidth": 0.8, "capsize": 2, "ecolor": "#334155"},
                label=label if ni == 0 else None,
            )
            ax_r.text(xpos, 100 * ci[1] + 0.5, f"{100 * v:.2f}", ha="center", fontsize=7.6)
    ax_rp = ax_r.twinx()
    for ni, name in enumerate(names):
        v = res["log_replay"][name]["progress_moving_mean"]
        ci = cis[("log_replay", name)]["progress_ci95"]
        xpos = ni + w
        ax_rp.bar(
            xpos,
            v,
            w * 0.92,
            color="#0ea5e9",
            alpha=1.0 if name == "learned_plus_shield" else 0.7,
            edgecolor="#1e293b",
            lw=1.0 if name == "learned_plus_shield" else 0.5,
            yerr=err(v, ci),
            error_kw={"elinewidth": 0.8, "capsize": 2, "ecolor": "#334155"},
            label="Progress" if ni == 0 else None,
        )
        ax_rp.text(xpos, ci[1] + 0.025, f"{v:.2f}", ha="center", fontsize=7.6)
    ax_rp.set_ylim(0, 1.35)
    ax_rp.set_ylabel("Route progress (moving references)")
    ax_rp.spines["top"].set_visible(False)
    ax_r.set_ylim(0, 32)
    ax_r.set_ylabel("Rate (% of scenarios)")
    ax_r.set_xticks(xa)
    ax_r.set_xticklabels([ABLATION_LABELS[n] for n in names])
    ax_r.set_xlim(-0.5, len(names) - 0.5)
    ax_r.set_title("Safety shield ablation study (log-replay traffic)", pad=10)
    h1, l1 = ax_r.get_legend_handles_labels()
    h2, l2 = ax_rp.get_legend_handles_labels()
    ax_r.legend(
        h1 + h2, l1 + l2, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.09), fontsize=9
    )
    pure = res["log_replay"]["pure_learned"]
    ax_r.text(
        0.0,
        -0.2,
        f"Pure learned for reference: collision {pct(pure['collision_rate'])}, "
        f"off-road {pct(pure['off_road_rate'])}, progress {pure['progress_moving_mean']:.2f}.",
        transform=ax_r.transAxes,
        fontsize=8.8,
        color="#475569",
    )
    fig.savefig(out, dpi=220)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
# Figure 3: latency


def figure_latency(lat: dict, out: Path) -> None:
    planners = ["learned_plus_shield", "pure_learned", "rule_based", "constant_velocity"]
    pcts = [("p50_ms", "p50"), ("p90_ms", "p90"), ("p95_ms", "p95"), ("p99_ms", "p99")]
    colors = ["#cbd5e1", "#94a3b8", "#475569", "#0f172a"]
    fig, ax = plt.subplots(figsize=(10.5, 6.0))
    fig.subplots_adjust(left=0.15, right=0.97, top=0.88, bottom=0.2)
    height = 0.19
    y = np.arange(len(planners))
    budget = 20.0
    for qi, ((key, label), color) in enumerate(zip(pcts, colors, strict=True)):
        vals = [lat["planners"][p][key] for p in planners]
        ypos = y + (qi - 1.5) * height
        ax.barh(
            ypos,
            vals,
            height * 0.9,
            color=color,
            label=label,
            edgecolor="#0f172a",
            lw=0.4,
        )
        for yp, v in zip(ypos, vals, strict=True):
            ax.text(v * 1.08, yp, f"{v:.3f}" if v < 0.1 else f"{v:.2f}", va="center", fontsize=8)
    ax.axvline(budget, color="#dc2626", ls="--", lw=1.6)
    ax.text(
        budget * 0.93,
        -0.55,
        "20 ms real-time budget",
        color="#dc2626",
        ha="right",
        va="center",
        fontsize=9.5,
        fontweight="bold",
    )
    ax.set_xscale("log")
    ax.set_xlim(0.008, 45)
    ax.set_ylim(len(planners) - 0.5, -0.75)
    ax.set_xlabel("Per-tick planning latency (ms, log scale)")
    ax.set_yticks(y)
    ax.set_yticklabels([PLANNER_LABELS[p].replace("\n", " ") for p in planners])
    gate = lat["gate_g7"]
    ax.set_title(
        "Single-process CPU planning latency, "
        f"{lat['num_scenarios']} test scenarios x {lat['timed_ticks_per_scenario']} ticks",
        pad=10,
    )
    ax.legend(title="Percentile", ncol=4, loc="lower right", fontsize=9.5)
    shield = lat["planners"]["learned_plus_shield"]
    fig.text(
        0.15,
        0.035,
        f"Learned + Shield: p50 {shield['p50_ms']:.2f} ms, p95 {shield['p95_ms']:.2f} ms, "
        f"p99 {shield['p99_ms']:.2f} ms, max {shield['max_ms']:.2f} ms.  "
        f"Gate G7 (p95 < {budget:.1f} ms/tick): {'PASS' if gate['passed'] else 'FAIL'}.\n"
        f"{lat['cpu_model']}, {lat['cpu_count']} logical CPUs, single process, "
        "numeric library threads pinned to 1.",
        fontsize=9,
        color="#334155",
    )
    fig.savefig(out, dpi=220)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results" / "cp3")
    parser.add_argument("--viewer-data", type=Path, default=ROOT / "viewer" / "data")
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "figures")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    bench = load_json(args.results / "benchmark_test_2000.json")
    lat = load_json(args.results / "latency_single_process.json")
    figure_bev(args.viewer_data, args.out / "bev_side_by_side.png")
    figure_benchmark(
        bench,
        args.results / "per_scenario_test_2000.jsonl",
        args.out / "benchmark_and_ablations.png",
    )
    figure_latency(lat, args.out / "latency_profile.png")
    for name in ("bev_side_by_side.png", "benchmark_and_ablations.png", "latency_profile.png"):
        print("wrote", args.out / name)


if __name__ == "__main__":
    main()
