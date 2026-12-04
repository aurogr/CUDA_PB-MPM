# Benchmarks

The standard scenes and the suite that runs them for the paper's accuracy, conservation and
cost figures.

```
uv run tools/bench.py bench/paper.toml                  # all cases, about 6 minutes
uv run tools/bench.py bench/paper.toml --case scaling   # one case
uv run tools/bench.py bench/paper.toml --report-only    # redo the figures from existing runs
```

Outputs go to `bench_out/paper/`:
- `runs/<case>/<variant>/<point>/`: one `mpm_run` directory per run. Complete runs with the
  same overrides are not run again; `--force` reruns them.
- `summary.csv`: one row per run.
- `figures/`: one figure per case.

## Scenes

| Scene | Purpose | Reference |
|---|---|---|
| `scenes/bench/cantilever_{2d,3d}.toml` | Beam clamped by a sticky collider, sagging under gravity; `tip` probe | Euler–Bernoulli static tip deflection δ = 1.5 ρ g L⁴ / (E h²) (plane strain in 2D: E / (1 − ν²)) and first period 2π L² / (1.8751² √(E h² / 12ρ)) |
| `scenes/bench/twisting_bar_3d.toml` | Clamped bar released spinning about its axis; `corner` probe traces the twist | Qualitative: torsional oscillation, J ≈ 1 |
| `scenes/bench/two_balls_{2d,3d}.toml` | Head-on collision without gravity or walls | Total momentum stays 0 |
| `scenes/neohookean_drop_3d.toml` | Ball thrown onto the floor | Contact, bounce, energy loss |

The scenes use the features the suite needs:
- `simulation.domain`, so a resolution sweep only changes `dx`.
- `simulation.explicit_cfl`, so a stiffness sweep keeps MLS-MPM at a fixed fraction of its
  stability limit.
- Sticky colliders (clamps), body `angular_velocity`, and `[[probes]]`.

All of these are documented in [scenes/README.md](../scenes/README.md).

## Summary columns

`tools/bench.py` derives one summary row per run from `metrics.csv` and `manifest.json`:

| Column | Meaning |
|---|---|
| `status` | `completed`, or `diverged` if any metric became NaN or infinite. `mpm_run` stops such runs with exit code 3. |
| `ms_per_step`, `wall_per_sim_second` | Host wall time spent stepping: per step, and per simulated second (the cost that matters when dt differs) |
| `gpu_ms_per_step`, `material_ms` … `integrate_ms` | GPU phase times (empty for `no_profile` cases, whose per-step synchronisation would distort small runs) |
| `energy_change_rel` | (E_end − E_0) / abs(E_0). E is kinetic plus gravitational energy, plus elastic energy for MLS-MPM. |
| `momentum_change_max` | Largest abs(p(t) − p(0)) over the run (kg·m/s). It is 0 in exact arithmetic for free bodies, but not with clamps or walls. |
| `j_min`, `j_mean_final` | Volume ratio |
| `probe_<name>_mid` | Midpoint of the probe's oscillation along its main axis: the static deflection for an undamped oscillation |
| `probe_<name>_late_mean`, `probe_<name>_period` | Mean displacement over the second half of the run, and the oscillation period from zero crossings |
| `ref_deflection`, `ref_period` | Beam theory, for cantilever cases with a hyperelastic material |

## Results (RTX 5060 Laptop GPU, CUDA 13.5, 2026-12-04)

### MLS-MPM against beam theory

**Stiffness sweep** (`cantilever_stiffness`: 3D, dx = 1/64, so 6.4 cells across the beam):

| E (Pa) | Tip deflection: MPM / theory (mm) | Period: MPM / theory (s) |
|---|---|---|
| 2e6 | 140 / 131 | – / 0.585 |
| 1e7 | 29.9 / 26.3 | 0.283 / 0.262 |
| 5e7 | 6.3 / 5.3 | 0.127 / 0.117 |

- The beam bends the right amount across a 25× range of E. At this resolution it is uniformly
  about 14% too soft and about 8% too slow.
- The 2e6 Pa case deflects 20% of its length, beyond small-deflection theory. Its 1.5 s run
  covers too few oscillations to measure a period.
- Explicit cost per simulated second grows as √E (5.6× for 25× E), because dt ∝ dx / c.

**Resolution sweep** (`cantilever_resolution`):
- At dx = 1/96 the error falls to +2.6% (3D) and +3.9% (2D). Convergence is not monotone
  (1/48 against 1/64), because the faces of the beam fall at different positions relative to
  the grid.

### PB-MPM: stiffness depends on iterations and dt

`cantilever_iterations` (3D, `elastic` constraint model, which has no E):

- **At dt = 0.25 ms**, tip deflection halves each time the iteration count doubles:
  152 → 81 → 41 → 20 → 10 mm for 2 → 32 iterations. Effective stiffness therefore grows
  linearly with iterations, and cost grows with it: 0.42 → 6.0 ms per step.
- **At dt = 1 ms**, 2 and 4 iterations let the beam collapse to the floor (427 mm), and 8–32
  iterations stay at about 150 mm.
- At 4× the time step the same constraints are 3.7× (8 iterations) to 15× (32 iterations) softer.

This dependence of stiffness on iteration count and time step is what the compliance-based
XPB-MPM formulation is meant to remove (docs/SOLVERS.md).

### Conservation

- **Two balls, 3D:**
  - MLS-MPM keeps total momentum at 1.4e-4 kg·m/s, which is float32 rounding in the atomics.
    It loses 10% of the energy over the collision.
  - PB-MPM (8 iterations, dt = 1 ms) keeps momentum at 1.6e-3 and loses 36%.
- **Twisting bar:** MLS-MPM keeps oscillating and loses 43% over 2 s, part of which goes into
  the clamp. PB-MPM damps the twist almost completely (−99%).

### Cost and scaling

`scaling`: two balls in 3D, dt = 0.25 ms for both solvers, no per-step synchronisation.

| Particles | MLS-MPM (ms/step) | MLS deterministic | PB-MPM, 8 it |
|---|---|---|---|
| 7.5k | 0.096 | 0.093 | 0.90 |
| 59k | 0.49 | 0.53 | 4.7 |
| 200k | 1.93 | 2.43 | 23.2 |
| 474k | 9.5 | 10.0 | 62.5 |

- Below about 10k particles, steps are bound by kernel-launch overhead.
- Deterministic transfers cost 5–25%.
- A PB-MPM iteration costs about the same as a whole MLS-MPM step, because each iteration does
  a full P2G/G2P round trip.

## Profile

Nsight Systems, 200k particles, 100 steps (`nsys profile --trace=cuda`):

| Kernel | MLS-MPM | PB-MPM (8 it) |
|---|---|---|
| P2G `scatterKernel` | 81% (1.26 ms per call) | 84% (2.4 ms per call, 8 calls per step) |
| G2P `gatherKernel` | 8% | 8% |
| Material (stress / constraints) | 4% | 5% |
| Integrate, grid update, other | 7% | 3% |

P2G dominates both solvers, and its share grows with particle count: MLS goes from 1.9 to
9.5 ms per step for 2.4× the particles. The likely cause is atomic contention and scattered
writes: particles are in creation order, so neighbouring threads hit unrelated grid nodes,
and nearby particles collide on the same nodes from different warps. Nsight Compute
confirmation is pending. It needs access to the GPU performance counters, which on Windows is
enabled in the NVIDIA Control Panel (Developer > Manage GPU Performance Counters) and needs
admin rights.

**Recommended next optimisation:** sort particles by cell (a radix sort of cell keys every
few steps), then accumulate P2G per warp or block in shared memory before the global atomics.
That is the standard fix for this profile and it benefits every solver, because they all share
`GridTransfer`.

Two things to handle when doing it:
- Probes must follow a stable particle id rather than an array index.
- Deterministic mode must stay bitwise reproducible, which it does if the fixed-point
  accumulation is kept.
