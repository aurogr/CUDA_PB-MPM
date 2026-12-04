# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib>=3.8"]
# ///
"""Run a benchmark suite with mpm_run and summarise it in a table and figures.

    uv run tools/bench.py bench/paper.toml                       # every case
    uv run tools/bench.py bench/paper.toml --case cantilever_stiffness
    uv run tools/bench.py bench/paper.toml --list                # cases and run counts
    uv run tools/bench.py bench/paper.toml --report-only         # figures from existing runs

A suite (bench/*.toml) lists cases. Each case names a scene, fixed overrides, an optional
sweep (one parameter, or several for a cartesian product) and variants (series in the
figures, e.g. one per solver). Every combination is one mpm_run run directory:

    <out>/runs/<case>/<variant>/<point>/       mpm_run outputs (skipped when already complete)
    <out>/summary.csv                          one row per run (see SUMMARY_COLUMNS)
    <out>/figures/<case>.{png,pdf}             sweep cases: one panel per metric in `plots`
    <out>/figures/<case>_dynamics.{png,pdf}    cases without a sweep: plot_runs.py figures

Runs execute one at a time, so their timings do not interfere.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import subprocess
import sys
import tomllib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_runs  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator  # noqa: E402
from plot_runs import SERIES, SURFACE, TEXT, TEXT_SECONDARY, plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REFERENCE_COLOR = "#6b6b6b"


# --------------------------------------------------------------------------- suite


def slug(value) -> str:
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value).replace("/", "_")


def load_suite(path: Path) -> dict:
    with open(path, "rb") as f:
        suite = tomllib.load(f)
    suite.setdefault("name", path.stem)
    for case in suite.get("cases", []):
        case.setdefault("set", [])
        case.setdefault("sweep", {})
        case.setdefault("variants", [{"label": "default"}])
        case.setdefault("plots", ["ms_per_step"])
        for v in case["variants"]:
            v.setdefault("set", [])
            v.setdefault("name", slug(v["label"]).lower().replace(" ", "_").replace("(", "").replace(")", ""))
    return suite


def expand(case: dict) -> list[dict]:
    """All runs of a case: variants x sweep points."""
    keys = list(case["sweep"].keys())
    points = list(itertools.product(*(case["sweep"][k] for k in keys))) or [()]
    runs = []
    for variant in case["variants"]:
        for point in points:
            sweep_set = [f"{k}={v!r}" if isinstance(v, str) else f"{k}={v}" for k, v in zip(keys, point)]
            name = "_".join(f"{k.split('.')[-1]}={slug(v)}" for k, v in zip(keys, point)) or "run"
            runs.append({
                "case": case["name"],
                "variant": variant["label"],
                "variant_dir": variant["name"],
                "scene": variant.get("scene", case["scene"]),
                "overrides": case["set"] + variant["set"] + sweep_set,
                "no_profile": variant.get("no_profile", case.get("no_profile", False)),
                "point": dict(zip(keys, point)),
                "dir_name": name,
            })
    return runs


# --------------------------------------------------------------------------- running


def run_one(run: dict, out_dir: Path, mpm_run: Path, force: bool) -> str:
    manifest_path = out_dir / "manifest.json"
    if manifest_path.exists() and not force:
        m = json.loads(manifest_path.read_text())
        if m.get("status") in ("completed", "diverged") and m["scene"]["overrides"] == run["overrides"]:
            return m["status"] + " (cached)"
    cmd = [str(mpm_run), str(ROOT / run["scene"]), "-o", str(out_dir), "-q"]
    for o in run["overrides"]:
        cmd += ["--set", o]
    if run["no_profile"]:
        cmd.append("--no-profile")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode not in (0, 3):  # 3: diverged (a result, not an error)
        sys.stderr.write(result.stderr)
        raise SystemExit(f"mpm_run failed ({result.returncode}) for {run['case']} / {run['variant']} / {run['dir_name']}")
    return json.loads(manifest_path.read_text())["status"]


# --------------------------------------------------------------------------- analysis


def scene_values(run_dir: Path) -> dict:
    with open(run_dir / "scene.toml", "rb") as f:
        return tomllib.load(f)


def cantilever_reference(scene: dict, length: float, thickness: float) -> tuple[float, float] | None:
    """Euler-Bernoulli static tip deflection (m, downwards positive) and first period (s) of a
    clamped beam under its own weight; plane strain in 2D. None for models without E."""
    mat = scene["materials"][0]
    if mat.get("model") not in ("neo_hookean", "fixed_corotated"):
        return None
    E, nu, rho = mat.get("youngs_modulus", 1e5), mat.get("poisson_ratio", 0.3), mat.get("density", 1000.0)
    sim = scene["simulation"]
    g = abs(sim.get("gravity", [0.0, -9.81])[1])
    if sim.get("dim", 3) == 2:
        E = E / (1.0 - nu * nu)
    # Rectangular section: I / A = h^2 / 12.
    deflection = 1.5 * rho * g * length**4 / (E * thickness**2)
    frequency = 1.8751**2 / (2.0 * math.pi * length**2) * math.sqrt(E * thickness**2 / (12.0 * rho))
    return deflection, 1.0 / frequency


def summarise(run: dict, run_dir: Path, case: dict) -> dict:
    data = plot_runs.load_run(run_dir)
    manifest = data["manifest"]
    c = data["col"]
    sim = manifest.get("simulation", {})
    result = manifest.get("result", {})
    t = c("time")
    total = c("total_energy")
    row = {
        "case": run["case"],
        "variant": run["variant"],
        **{f"x:{k}": v for k, v in run["point"].items()},
        "status": manifest.get("status", "?"),
        "dim": sim.get("dim"),
        "solver": sim.get("solver"),
        "iterations": sim.get("iterations"),
        "dx": sim.get("dx"),
        "dt": sim.get("dt"),
        "particles": result.get("particles"),
        "steps": result.get("steps"),
        "sim_time": t[-1],
        "wall_s": result.get("wall_seconds"),
        "ms_per_step": result.get("stepping_ms_per_step"),
    }
    row["wall_per_sim_second"] = (row["ms_per_step"] or math.nan) / 1000.0 / row["dt"] if row["dt"] else math.nan
    phases = plot_runs.phase_means(data)
    row["gpu_ms_per_step"] = phases["gpu_ms_per_step"]
    for column, _ in plot_runs.PHASES:
        row[column] = phases[column]
    row["energy_initial"] = total[0]
    row["energy_final"] = total[-1]
    row["energy_change_rel"] = (total[-1] - total[0]) / abs(total[0]) if total[0] else math.nan
    p0 = [c(f"momentum_{a}")[0] for a in "xyz"]
    row["momentum_change_max"] = max(
        math.dist(p0, p) for p in zip(c("momentum_x"), c("momentum_y"), c("momentum_z")))
    row["j_min"] = min(c("j_min"))
    row["j_mean_final"] = c("j_mean")[-1]

    # Probes: displacement along the axis where the probe moves most.
    probes = sorted({k[len("probe_"):-2] for k in data["rows"][0] if k.startswith("probe_")})
    for name in probes:
        best = None
        for axis in "xyz":
            d = [v - c(f"probe_{name}_{axis}")[0] for v in c(f"probe_{name}_{axis}")]
            span = max(d) - min(d)
            if best is None or span > best[0]:
                best = (span, axis, d)
        _, axis, d = best
        late = d[len(d) // 2:]
        mean_late = sum(late) / len(late)
        crossings = [t[i] for i in range(1, len(d)) if d[i - 1] - mean_late < 0 <= d[i] - mean_late]
        row[f"probe_{name}_axis"] = axis
        row[f"probe_{name}_mid"] = 0.5 * (min(d) + max(d))  # oscillation centre
        row[f"probe_{name}_late_mean"] = mean_late
        row[f"probe_{name}_period"] = (crossings[-1] - crossings[0]) / (len(crossings) - 1) if len(crossings) > 2 else math.nan

    ref = case.get("reference")
    if ref and ref.get("kind") == "cantilever":
        values = cantilever_reference(scene_values(run_dir), ref["free_length"], ref["thickness"])
        row["ref_deflection"], row["ref_period"] = values if values else (math.nan, math.nan)
    return row


# --------------------------------------------------------------------------- figures

# metric -> (label, function of a summary row, log scale allowed)
METRICS = {
    "tip_deflection": ("Tip deflection (mm)", lambda r, probe: -1000.0 * r.get(f"probe_{probe}_mid", math.nan)),
    "tip_period": ("Oscillation period (s)", lambda r, probe: r.get(f"probe_{probe}_period", math.nan)),
    "ms_per_step": ("Wall time per step (ms)", lambda r, probe: r["ms_per_step"]),
    "gpu_ms_per_step": ("GPU time per step (ms)", lambda r, probe: r["gpu_ms_per_step"]),
    "wall_per_sim_second": ("Wall time per simulated second (s)", lambda r, probe: r["wall_per_sim_second"]),
    "energy_change": ("Energy change over the run (%)", lambda r, probe: 100.0 * r["energy_change_rel"]),
    "j_min": ("Minimum volume ratio J", lambda r, probe: r["j_min"]),
    "momentum_change": ("Max momentum change (kg·m/s)", lambda r, probe: r["momentum_change_max"]),
}
REFERENCES = {"tip_deflection": ("ref_deflection", 1000.0), "tip_period": ("ref_period", 1.0)}


def style(ax, xlabel: str, ylabel: str) -> None:
    plot_runs.style_axes(ax, ylabel)
    ax.set_xlabel(xlabel, color=TEXT, fontsize=9)


def tidy_log_axis(axis, values: list[float]) -> None:
    """Log axis with ticks at the plotted values (at most 8) instead of crowded minor labels."""
    distinct = sorted({v for v in values if v > 0 and math.isfinite(v)})
    axis.set_minor_formatter(NullFormatter())
    if 2 <= len(distinct) <= 8:
        axis.set_major_locator(FixedLocator(distinct))
        axis.set_minor_locator(NullLocator())
        axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.3g}"))


def is_log(values: list[float]) -> bool:
    finite = [v for v in values if v and v > 0 and math.isfinite(v)]
    return len(finite) >= 2 and max(finite) / min(finite) >= 8


def plot_sweep(case: dict, rows: list[dict], out: Path) -> None:
    key = next(iter(case["sweep"]))
    x_axis = case.get("x", key)  # a sweep key, or a summary column such as "particles"
    x_label = case.get("x_label", x_axis)
    probe = case.get("reference", {}).get("probe", case.get("probe", "tip"))
    plots = case["plots"]
    cols = min(len(plots), 3)
    nrows = math.ceil(len(plots) / cols)
    width = max(3.4 * cols, 1.9 * len(case["variants"]) + 1.0)  # room for the legend
    fig, axes = plt.subplots(nrows, cols, figsize=(width, 2.8 * nrows), constrained_layout=True, squeeze=False)
    variants = [v["label"] for v in case["variants"]]
    diverged = [r for r in rows if r["status"] != "completed"]

    for k, metric in enumerate(plots):
        ax = axes[k // cols][k % cols]
        ylabel, value = METRICS[metric]
        all_x, all_y = [], []
        for i, variant in enumerate(variants):
            pts = sorted(
                (float(r[f"x:{x_axis}"] if f"x:{x_axis}" in r else r[x_axis]), value(r, probe), r)
                for r in rows if r["variant"] == variant and r["status"] == "completed")
            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            all_x += xs
            all_y += ys
            label = variant if len(variants) > 1 else None
            ax.plot(xs, ys, color=SERIES[i], linewidth=2, marker="o", markersize=5, markeredgecolor=SURFACE,
                    markeredgewidth=1.5, label=label)
            if metric in REFERENCES:
                # Beam theory, dashed: grey for one series, the series colour for several.
                column, scale = REFERENCES[metric]
                ref = [(p[0], scale * p[2].get(column, math.nan)) for p in pts]
                ref = [(a, b) for a, b in ref if math.isfinite(b)]
                if ref:
                    ax.plot([a for a, _ in ref], [b for _, b in ref],
                            color=REFERENCE_COLOR if len(variants) == 1 else SERIES[i], linewidth=1.2,
                            linestyle="--", label="Euler–Bernoulli (dashed)" if i == 0 else None)
                    all_y += [b for _, b in ref]
        style(ax, x_label, ylabel)
        if is_log(all_x):
            ax.set_xscale("log")
            tidy_log_axis(ax.xaxis, all_x)
        if is_log(all_y):
            ax.set_yscale("log")
            ax.yaxis.set_minor_formatter(NullFormatter())
    for k in range(len(plots), nrows * cols):
        axes[k // cols][k % cols].set_visible(False)

    handles, names = axes[0][0].get_legend_handles_labels()
    for ax in axes.flat:  # the reference line may only appear in a later panel
        for h, n in zip(*ax.get_legend_handles_labels()):
            if n not in names:
                handles.append(h)
                names.append(n)
    if names:
        fig.legend(handles, names, loc="outside upper center", ncol=min(len(names), 4), frameon=False, fontsize=8,
                   labelcolor=TEXT)
    if diverged:
        fig.text(0.01, 0.0, f"Not plotted: {len(diverged)} run(s) that diverged.", fontsize=7.5, color=TEXT_SECONDARY,
                 va="bottom")
    for ext in ("png", "pdf"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=200, facecolor=SURFACE)
    plt.close(fig)


# --------------------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("suite", type=Path)
    ap.add_argument("--case", action="append", default=[], help="only these cases (repeatable)")
    ap.add_argument("-o", "--out", type=Path, help="output directory (default: bench_out/<suite>)")
    ap.add_argument("--mpm-run", type=Path, default=ROOT / "build/bin/Release/mpm_run", help="mpm_run executable")
    ap.add_argument("--force", action="store_true", help="rerun runs that are already complete")
    ap.add_argument("--list", action="store_true", help="list the cases and exit")
    ap.add_argument("--report-only", action="store_true", help="do not run anything; summarise existing runs")
    args = ap.parse_args()

    suite = load_suite(args.suite)
    cases = [c for c in suite["cases"] if not args.case or c["name"] in args.case]
    unknown = set(args.case) - {c["name"] for c in suite["cases"]}
    if unknown:
        raise SystemExit(f"unknown case(s): {', '.join(sorted(unknown))}")
    out = args.out or ROOT / "bench_out" / suite["name"]

    if args.list:
        for c in cases:
            print(f"{c['name']:32s} {len(expand(c)):3d} runs  {c.get('description', '')}")
        return

    summary = []
    for case in cases:
        runs = expand(case)
        print(f"[bench] {case['name']}: {len(runs)} run(s)")
        rows = []
        for i, run in enumerate(runs):
            run_dir = out / "runs" / case["name"] / run["variant_dir"] / run["dir_name"]
            if args.report_only:
                if not (run_dir / "manifest.json").exists():
                    print(f"  missing {run_dir}")
                    continue
                status = json.loads((run_dir / "manifest.json").read_text())["status"]
            else:
                status = run_one(run, run_dir, args.mpm_run, args.force)
            print(f"  [{i + 1}/{len(runs)}] {run['variant']} {run['dir_name']}: {status}")
            rows.append(summarise(run, run_dir, case))
        summary += rows

        figures = out / "figures"
        figures.mkdir(parents=True, exist_ok=True)
        if case["sweep"]:
            plot_sweep(case, rows, figures / case["name"])
        elif rows:
            dirs = [out / "runs" / case["name"] / r["variant_dir"] / r["dir_name"] for r in runs]
            data = [plot_runs.load_run(d) for d in dirs]
            labels = [r["variant"] for r in runs]
            plot_runs.plot_dynamics(data, labels, figures / case["name"])
            plot_runs.plot_timing(data, labels, figures / case["name"])

    if not summary:
        return
    columns = []
    for row in summary:
        columns += [k for k in row if k not in columns]
    out.mkdir(parents=True, exist_ok=True)
    name = "summary.csv" if not args.case else f"summary_{'_'.join(args.case)}.csv"
    with open(out / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        for row in summary:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in row.items()})
    print(f"[bench] wrote {out / name} and figures in {out / 'figures'}")


if __name__ == "__main__":
    main()
