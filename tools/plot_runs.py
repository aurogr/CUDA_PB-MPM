# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib>=3.8"]
# ///
"""Compare mpm_run output directories in paper-ready figures.

    uv run tools/plot_runs.py runs/a runs/b --label "6 it" --label "12 it" -o figures/iters

Writes <out>_dynamics.{png,pdf} (kinetic energy, energy drift, momentum, volume ratio over
simulated time, one colour per run), <out>_timing.{png,pdf} (GPU time per step by solver
phase) and <out>_summary.csv with the numbers behind the timing figure.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Categorical palette (validated light-mode order). Runs take slots in order; never cycled.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT = "#1f1f1f"
TEXT_SECONDARY = "#6b6b6b"
GRID = "#e6e6e6"
SURFACE = "#ffffff"

PHASES = [  # (csv column, label)
    ("material_ms", "Material"),  # constraint projection (PB) or stress evaluation (MLS)
    ("p2g_ms", "P2G"),
    ("grid_ms", "Grid update"),
    ("g2p_ms", "G2P"),
    ("integrate_ms", "Integrate"),
]


def load_run(path: Path) -> dict:
    with open(path / "metrics.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit(f"{path}: metrics.csv is empty")
    for r in rows:  # runs written before the material phase was renamed
        if "material_ms" not in r and "constraints_ms" in r:
            r["material_ms"] = r["constraints_ms"]
    manifest = {}
    if (path / "manifest.json").exists():
        manifest = json.loads((path / "manifest.json").read_text())

    def col(name: str) -> list[float]:
        return [float(r[name]) if r[name] != "" else math.nan for r in rows]

    return {"path": path, "manifest": manifest, "rows": rows, "col": col}


def style_axes(ax, ylabel: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bdbdbd")
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=8)
    ax.set_ylabel(ylabel, color=TEXT, fontsize=9)
    ax.set_xlabel("Simulated time (s)", color=TEXT, fontsize=9)


def label_line_ends(ax, ends: list[tuple[float, float, str, str]], min_gap_pt: float = 10.0) -> None:
    """Direct labels at the right ends of lines (text ink, colour dot on the line end).
    Labels are spread vertically so they never overlap, keeping their order."""
    if not ends:
        return
    fig = ax.figure
    fig.canvas.draw()  # finalise limits so data -> display conversion is right
    to_pt = 72.0 / fig.dpi
    placed = []
    for x, y, text, color in ends:
        px, py = ax.transData.transform((x, y))
        placed.append([py * to_pt, x, y, text, color])
    placed.sort(key=lambda e: e[0])
    for i in range(1, len(placed)):
        placed[i][0] = max(placed[i][0], placed[i - 1][0] + min_gap_pt)
    # Re-centre the stack on the original positions.
    shift = (sum(ax.transData.transform((e[1], e[2]))[1] * to_pt for e in placed) - sum(e[0] for e in placed)) / len(placed)
    for target, x, y, text, color in placed:
        ax.plot([x], [y], marker="o", markersize=4, color=color, markeredgecolor=SURFACE, markeredgewidth=1)
        dy = target + shift - ax.transData.transform((x, y))[1] * to_pt
        ax.annotate(text, (x, y), xytext=(6, dy), textcoords="offset points", va="center", fontsize=7.5,
                    color=TEXT, annotation_clip=False)


def plot_dynamics(runs: list[dict], labels: list[str], out: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2), constrained_layout=True)
    panels = [
        (axes[0][0], "Kinetic energy (J)"),
        (axes[0][1], "Energy change E(t) − E(0) (J)"),
        (axes[1][0], "Linear momentum |p| (kg·m/s)"),
        (axes[1][1], "Volume ratio J (mean, min–max band)"),
    ]
    direct = len(runs) <= 4
    ends: dict[int, list] = {k: [] for k in range(len(panels))}
    for i, (run, label) in enumerate(zip(runs, labels)):
        color = SERIES[i]
        c = run["col"]
        t = c("time")
        ke = c("kinetic_energy")
        total = c("total_energy")
        drift = [e - total[0] for e in total]
        p = [math.sqrt(a * a + b * b + d * d) for a, b, d in zip(c("momentum_x"), c("momentum_y"), c("momentum_z"))]
        jmin, jmean, jmax = c("j_min"), c("j_mean"), c("j_max")
        series = [ke, drift, p, jmean]
        for k, ((ax, _), y) in enumerate(zip(panels, series)):
            ax.plot(t, y, color=color, linewidth=1.5, label=label, solid_capstyle="round")
            last = [(a, b) for a, b in zip(t, y) if not math.isnan(b)]
            if last:
                ends[k].append((last[-1][0], last[-1][1], label, color))
        panels[3][0].fill_between(t, jmin, jmax, color=color, alpha=0.15, linewidth=0)
    for ax, ylabel in panels:
        style_axes(ax, ylabel)
        ax.margins(x=0.02)
    if direct:
        # Leave room for the end labels, then place them.
        for k, (ax, _) in enumerate(panels):
            lo, hi = ax.get_xlim()
            ax.set_xlim(lo, hi + 0.18 * (hi - lo))
            label_line_ends(ax, ends[k])
    if len(runs) >= 2:
        handles, names = panels[0][0].get_legend_handles_labels()
        fig.legend(handles, names, loc="outside upper center", ncol=min(len(runs), 4), frameon=False, fontsize=8,
                   labelcolor=TEXT)
    for ext in ("png", "pdf"):
        fig.savefig(out.with_name(out.name + f"_dynamics.{ext}"), dpi=200, facecolor=SURFACE)
    plt.close(fig)


def phase_means(run: dict) -> dict[str, float]:
    # Skip the initial row (no steps) and rows without GPU timings.
    rows = [r for r in run["rows"][1:] if r["gpu_ms_per_step"] != ""]
    weights = [float(r["interval_steps"]) for r in rows]
    total = sum(weights)
    out = {}
    for column, _ in PHASES + [("gpu_ms_per_step", ""), ("wall_ms_per_step", "")]:
        vals = [float(r[column]) * w for r, w in zip(rows, weights) if r[column] != ""]
        out[column] = sum(vals) / total if total and vals else math.nan
    return out


def plot_timing(runs: list[dict], labels: list[str], out: Path) -> list[dict]:
    means = [phase_means(r) for r in runs]
    summary = []
    for label, run, m in zip(labels, runs, means):
        result = run["manifest"].get("result", {})
        summary.append({"run": label, "particles": result.get("particles", ""),
                        **{k: round(v, 4) for k, v in m.items()}})
    if all(math.isnan(m["gpu_ms_per_step"]) for m in means):
        print("no GPU phase timings in these runs (run without --no-profile); skipping timing figure")
        return summary

    fig, ax = plt.subplots(figsize=(7.2, 0.6 + 0.45 * len(runs)), constrained_layout=True)
    y = list(range(len(runs)))[::-1]
    left = [0.0] * len(runs)
    widest = max(m["gpu_ms_per_step"] for m in means)
    for k, (column, name) in enumerate(PHASES):
        widths = [m[column] for m in means]
        ax.barh(y, widths, left=left, height=0.55, color=SERIES[k], edgecolor=SURFACE, linewidth=1.5, label=name)
        for yi, l, w in zip(y, left, widths):
            if w > 0.08 * widest:  # value on the segment where it fits
                ax.text(l + w / 2, yi, f"{w:.2f}", ha="center", va="center", fontsize=7, color=TEXT)
        left = [a + b for a, b in zip(left, widths)]
    for yi, total in zip(y, left):
        ax.text(total + 0.01 * widest, yi, f"{total:.2f} ms", va="center", fontsize=7.5, color=TEXT)
    ax.set_yticks(y, labels, fontsize=8, color=TEXT)
    ax.set_xlabel("GPU time per step (ms)", color=TEXT, fontsize=9)
    ax.set_xlim(0, widest * 1.15)
    ax.grid(True, axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="x", colors=TEXT_SECONDARY, labelsize=8)
    ax.tick_params(axis="y", length=0)
    fig.legend(loc="outside upper center", ncol=len(PHASES), frameon=False, fontsize=8, labelcolor=TEXT)
    for ext in ("png", "pdf"):
        fig.savefig(out.with_name(out.name + f"_timing.{ext}"), dpi=200, facecolor=SURFACE)
    plt.close(fig)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path, help="mpm_run output directories")
    ap.add_argument("--label", action="append", default=[], help="label per run, in order (default: directory name)")
    ap.add_argument("-o", "--out", type=Path, default=Path("figures/runs"), help="output path prefix")
    args = ap.parse_args()

    if len(args.runs) > len(SERIES):
        raise SystemExit(f"at most {len(SERIES)} runs per figure; split them into several figures")
    labels = args.label + [r.name for r in args.runs[len(args.label):]]
    runs = [load_run(r) for r in args.runs]
    args.out.parent.mkdir(parents=True, exist_ok=True)

    plot_dynamics(runs, labels, args.out)
    summary = plot_timing(runs, labels, args.out)
    with open(args.out.with_name(args.out.name + "_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    print(f"wrote {args.out}_dynamics.(png|pdf), {args.out}_timing.(png|pdf), {args.out}_summary.csv")


if __name__ == "__main__":
    main()
