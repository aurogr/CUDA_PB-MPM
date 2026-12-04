# XPB-MPM

GPU material point method (MPM) solvers in CUDA, for 2D and 3D, built as the research
codebase for a paper on an extended position-based MPM (XPB-MPM). It currently contains two
solvers:
- **PB-MPM**: position-based MPM (Lewin et al., SIGGRAPH 2024), with water, snow and elastic
  constraints.
- **Explicit MLS-MPM** (Hu et al. 2018), with fixed-corotated and Neo-Hookean hyperelasticity,
  weakly compressible water, and snow plasticity.

Both share one dimension-generic core, one grid transfer, and one physical material
description. Simulations are described by TOML scene files. They run headless with metrics
for papers, or interactively in a Vulkan + ImGui viewer that reads particles straight from
CUDA.

![The viewer running the legacy 2D scene with a snow jet](docs/images/viewer_panel.png)

## Contents

- [Features](#features)
- [Gallery](#gallery)
- [Building](#building)
- [Quick start](#quick-start)
- [The viewer](#the-viewer)
- [Scenes](#scenes)
- [Headless runs and metrics](#headless-runs-and-metrics)
- [Solvers and materials](#solvers-and-materials)
- [Benchmarks](#benchmarks)
- [Performance](#performance)
- [Source layout](#source-layout)
- [Documentation](#documentation)
- [Status and roadmap](#status-and-roadmap)

## Features

- **2D and 3D in one binary.** The core is templated on the dimension; the scene picks it at
  run time.
- **Two solver families on shared code.** Kinematics, plasticity, hyperelastic energies and
  stresses, the particle-grid transfer, and colliders are written once. Each solver keeps only
  its own material kernel (constraint projection or stress evaluation). See
  [docs/SOLVERS.md](docs/SOLVERS.md).
- **Scene files.** TOML descriptions of the domain, solver, materials, colliders (spheres,
  rotated boxes, sticky clamps), bodies, emitters and probes. Any value can be overridden from
  the command line (`--set materials.rubber.youngs_modulus=2e6`).
- **Headless runner.** `mpm_run` writes:
  - a manifest (git revision, GPU, CUDA version, overrides, timings);
  - `metrics.csv` (energies, momenta, volume ratios, per-phase GPU timings, probe positions);
  - optional PLY snapshots.

  It also detects runs that blow up.
- **Deterministic mode.** Fixed-point particle-to-grid accumulation makes runs bitwise
  reproducible, independent of thread scheduling and of particle order.
- **Interactive viewer.** Vulkan 1.3 and ImGui, with CUDA writing particles into Vulkan
  buffers. It can:
  - change materials, time step, iterations and emitters live;
  - colour particles by material, speed or volume ratio;
  - show per-phase GPU timings;
  - save scripted PNG screenshots.
- **Benchmark suite.** Standard scenes: cantilever (against Euler–Bernoulli beam theory),
  twisting bar, two-ball collision and ball drop. Parameter sweeps run through one command and
  produce a summary table and paper-ready figures.
- **Performance.** Particles are sorted by grid cell, and the particle-to-grid transfer sums
  contributions within each warp before its atomics. It handles about 474k particles at
  2.2 ms per explicit step on a laptop RTX 5060.

## Gallery

| | |
|---|---|
| ![Water ball with an incoming jet, 3D PB-MPM](docs/images/legacy_3d_water.png) | ![Neo-Hookean ball coloured by speed, 3D MLS-MPM](docs/images/neohookean_drop_3d_speed.png) |
| **`legacy_3d`**, PB-MPM water: the ball collapses while a jet pours in (`--set emitters.0.enabled=true`). | **`neohookean_drop_3d`**, MLS-MPM Neo-Hookean ball in flight, coloured by speed. Its spin shows as a gradient. |
| ![Cantilever beam clamped at one end](docs/images/cantilever_3d.png) | ![Twisting bar coloured by speed](docs/images/twisting_bar_3d.png) |
| **`bench/cantilever_3d`**: beam held by a sticky clamp (blue box) and sagging under gravity. A tip probe is compared with beam theory. | **`bench/twisting_bar_3d`**: clamped bar released spinning, coloured by speed. The free end winds up. |
| ![Two balls colliding, coloured by volume ratio](docs/images/two_balls_3d_volume.png) | ![Elastic block sliding down a rotated ramp](docs/images/elastic_ramp_3d.png) |
| **`bench/two_balls_3d`** at impact, coloured by volume ratio J. Blue is compressed, grey is J = 1. | **`elastic_ramp_3d`**: PB-MPM elastic block sliding down a ramp tilted 25° (rotated box collider, friction). |
| ![Elastic disk in 2D](docs/images/elastic_drop_2d.png) | ![The viewer with a 3D scene and the speed colour map](docs/images/viewer_3d_panel.png) |
| **`elastic_drop_2d`**: 2D PB-MPM elastic disk after its first bounce. | The viewer panel with a 3D MLS-MPM scene: the explicit stability limit, live material edits, the colour-map legend and performance figures. |

`uv run tools/screenshots.py` regenerates these images. They are rendered with
`mpm_viewer --frames N --screenshot`. Keep the mouse and keyboard away from the window while
it runs.

## Building

### Requirements

- Windows with Visual Studio 2022 (the "Desktop development with C++" workload). The code is
  portable C++20/CUDA, but only Windows/MSVC builds are tested.
- CUDA Toolkit 12.8 or newer. 13.x is recommended, and Blackwell GPUs need 12.8 or newer. The
  build targets the GPUs present at configure time (`CMAKE_CUDA_ARCHITECTURES=native`).
- For the viewer, a GPU driver with Vulkan 1.3 (any recent NVIDIA driver). The Vulkan SDK is
  not needed: Conan provides the headers, volk and the shader compiler. Install the SDK only
  for the validation layer (`mpm_viewer --validation`).
- Conan 2, CMake 3.25 or newer, and Ninja. For example, without admin rights:
  ```
  uv tool install conan
  uv tool install cmake
  uv tool install ninja
  conan profile detect
  ```
- [uv](https://docs.astral.sh/uv/), for the Python tools (plots, benchmarks, screenshots).
  Each script declares its own dependencies.

### One-shot build

This installs the dependencies, configures, builds and runs the tests:
```
conan build . -pr:a conan/profiles/msvc -s build_type=Release --build=missing
```

### Day-to-day workflow

Install the dependencies once per configuration, and again whenever `conanfile.py` changes:
```
conan install . -pr:a conan/profiles/msvc -s build_type=Release --build=missing
conan install . -pr:a conan/profiles/msvc -s build_type=Debug   --build=missing
```
This writes `CMakeUserPresets.json`. Then, from a shell that has the MSVC environment:
```
cmake --preset conan-default
cmake --build --preset conan-release      # or conan-debug
ctest --preset conan-release              # add -LE gui to skip tests that open a window
```
`build\generators\conanbuild.bat` (in `cmd`) or a Developer PowerShell provides that
environment. VS Code's CMake Tools picks up the same presets and sets up the environment
itself.

The executables are written to `build/bin/<Config>/`:

| Executable | Purpose |
|---|---|
| `mpm_viewer` | Interactive Vulkan + ImGui viewer |
| `mpm_run` | Runs a scene headless and records metrics |
| `mpm_tests` | Catch2 unit tests, GPU physics tests, and the regression test against the legacy solver |

## Quick start

```
build\bin\Release\mpm_viewer scenes\legacy_2d.toml
build\bin\Release\mpm_viewer scenes\neohookean_drop_3d.toml --color speed
build\bin\Release\mpm_run scenes\bench\cantilever_3d.toml -o runs\cantilever
uv run tools/plot_runs.py runs\cantilever -o figures\cantilever
```

## The viewer

```
mpm_viewer [scene.toml] [--set key=value]... [--paused] [--color material|speed|volume]
           [--hide-ui] [--frames N [--screenshot out.png]] [--no-vsync] [--validation]
```

The panel on the left has these sections:
- **Scene:** choose any file in `scenes/`, including subfolders. Reload, see the description
  and any load warnings.
- **Run:** play, pause and single-step. Pacing is real time, or a fixed number of steps per
  frame. Edit dt and, for PB-MPM, the iteration count. For MLS-MPM the panel shows the explicit
  stability limit dx/c and highlights a dt above it.
- **Materials:** edit the parameters the solver uses, live: E, ν, bulk modulus, plasticity
  limits, and PB-MPM relaxation, viscosity and elasticity ratio. Reload restores the file's
  values.
- **Emitters:** turn them on or off, and change their speed and material.
- **View:** colour by material, speed (sequential map) or volume ratio J (diverging around
  1), with a legend. Set the particle radius, show or hide the domain and colliders, reset the
  camera, take a screenshot, hide the panel.
- **Performance:** frame rate, steps per second, speed relative to real time, and optionally
  the GPU time per solver phase.

| Input | Action |
|---|---|
| Left drag | Orbit (3D), pan (2D) |
| Right or middle drag, Shift + left drag | Pan |
| Wheel | Zoom |
| Space / N | Play–pause / single step |
| R | Reload the scene |
| C | Cycle the colour mode |
| F | Reset the camera |
| H | Hide or show the panel |
| P | Save a screenshot to `screenshots/` |

Figures can be rendered without interaction:
```
mpm_viewer scenes/neohookean_drop_3d.toml --frames 240 --hide-ui --color speed --screenshot figures/drop.png
```

How it works: the Vulkan device is matched to the CUDA device by UUID. CUDA writes particle
positions, a scalar and material ids into exported Vulkan buffers (one set per frame in
flight). Particles are drawn as camera-facing discs, shaded as spheres in 3D. The shaders are
compiled to SPIR-V at build time and embedded in the executable.

## Scenes

A scene is a TOML file. [scenes/README.md](scenes/README.md) is the full reference for every
key. Run it headless with `mpm_run` or interactively with `mpm_viewer`.

| Scene | Solver | What it shows |
|---|---|---|
| `legacy_2d`, `legacy_3d` | PB-MPM | The scenes the original apps hard-coded: water, snow and elastic materials, sphere obstacles (2D), an optional jet. The regression reference. |
| `elastic_drop_2d`, `elastic_drop_3d` | PB-MPM | An elastic ball thrown onto the floor |
| `elastic_ramp_3d` | PB-MPM | An elastic block sliding down a rotated ramp with friction |
| `neohookean_drop_2d`, `neohookean_drop_3d` | MLS-MPM | The drop with a Neo-Hookean ball |
| `bench/cantilever_2d`, `bench/cantilever_3d` | MLS-MPM | Beam clamped at one end, with a tip probe and beam-theory reference |
| `bench/twisting_bar_3d` | MLS-MPM | Clamped bar released spinning: torsional oscillation |
| `bench/two_balls_2d`, `bench/two_balls_3d` | MLS-MPM | Head-on collision without gravity: momentum conservation |

The solver is part of the scene. To run a scene with the other solver, override it together
with a model that solver implements:
```
--set solver.type=pbmpm --set materials.rubber.model=elastic --set simulation.dt=0.001
```

Overrides use `path.to.key=value`. Array elements are addressed by position
(`bodies.0.radius`) or by name (`materials.water.density`), and bare words are strings.

## Headless runs and metrics

```
mpm_run scene.toml [-o dir] [--set key=value]... [--end-time s] [--metrics-interval s]
        [--snapshot-interval s] [--deterministic] [--no-profile] [-q]
```

Examples:
```
mpm_run scenes/elastic_drop_3d.toml -o runs/drop --set solver.iterations=12
mpm_run scenes/neohookean_drop_3d.toml -o runs/drop_mls
mpm_run scenes/legacy_2d.toml --end-time 1 --snapshot-interval 0.02 --deterministic
```

Each run directory holds:

| File | Content |
|---|---|
| `manifest.json` | Scene path and overrides, git revision, GPU, CUDA versions, effective dt, probe sizes, warnings, wall time, ms per step, status |
| `scene.toml` | The scene with the overrides applied: `mpm_run runs/drop/scene.toml` repeats the run |
| `metrics.csv` | One row per metrics interval: time, kinetic, gravitational and elastic energy, linear and angular momentum, centre of mass, bounds, volume ratio J (min, mean, max), wall and GPU time per step by solver phase, and `probe_<name>_{x,y,z}` |
| `snapshots/*.ply` | Particles (position, velocity, J, material) every snapshot interval |

- If any metric becomes NaN or infinite, `mpm_run` stops, marks the run `diverged` in the
  manifest, and exits with code 3.
- **Deterministic mode** (`--deterministic` or `simulation.deterministic = true`) accumulates
  P2G in 64-bit fixed point. Repeated runs are then bit-identical, whatever the particle sort
  interval. It costs little on small scenes and up to 2.2× at 474k particles (docs/BENCHMARKS.md). Without it,
  float atomics make repeated runs differ slightly.
- `uv run tools/plot_runs.py dirA dirB --label A --label B -o figures/cmp` compares runs: it
  plots energy, momentum, volume ratio and GPU time by phase, and writes a summary CSV.

## Solvers and materials

Materials are described physically (density, Young's modulus E, Poisson's ratio ν, bulk
modulus, plasticity limits). Each solver implements a set of models, and a scene that pairs a
solver with a model it lacks fails at load time, naming the material.

| Model | `pbmpm` | `mls` |
|---|---|---|
| `water` | Volume constraint (`relaxation`, `viscosity`) | Weakly compressible, Ψ = K/2 (J − 1)² (`bulk_modulus`) |
| `snow` | Corotated constraint + Stomakhin plasticity | Fixed corotated + Stomakhin plasticity |
| `elastic` | Shape/volume constraint blend (`elasticity_ratio`) | — (no energy) |
| `fixed_corotated` | — (XPB-MPM work) | Hyperelastic (E, ν) |
| `neo_hookean` | — (XPB-MPM work) | Hyperelastic (E, ν) |

- **MLS-MPM time step.** It is explicit, so dt must stay below about dx / c, where c is the
  fastest elastic wave speed. A scene above the limit loads with a warning. Setting
  `simulation.explicit_cfl = 0.5` instead makes dt = 0.5 dx / c automatically.
- **PB-MPM stiffness** depends on the iteration count and dt (see Benchmarks). Removing that
  dependence is the motivation for XPB-MPM.

[docs/SOLVERS.md](docs/SOLVERS.md) describes how the solver families share code and where new
solvers and models go. It also records the designs deferred for later: the stable Neo-Hookean
model and implicit MPM.

## Benchmarks

```
uv run tools/bench.py bench/paper.toml                  # about 6 minutes on a laptop RTX 5060
uv run tools/bench.py bench/paper.toml --case scaling   # one case
uv run tools/bench.py bench/paper.toml --report-only    # figures from existing runs
```

A suite file lists cases, variants (series) and parameter sweeps. Each combination runs once
through `mpm_run`, and completed runs are reused. The tool writes `bench_out/<suite>/`, with
the run directories, `summary.csv` and one figure per case.

| | |
|---|---|
| ![Cantilever stiffness sweep](docs/images/bench_cantilever_stiffness.png) | ![PB-MPM iterations sweep](docs/images/bench_cantilever_iterations.png) |

The left figure is the MLS-MPM cantilever across a 25× range of E. It follows beam theory and
is about 14% too soft at 6 cells across the beam (2.6% at dx = 1/96). Cost per simulated
second grows as √E. The right figure is the PB-MPM cantilever: deflection halves with each
doubling of iterations, and the same material is 3.7–15× softer at 4× the time step.

![Cost per step against particle count](docs/images/bench_scaling.png)

[docs/BENCHMARKS.md](docs/BENCHMARKS.md) has the scene definitions, the meaning of every summary
column, all results, and the Nsight profile.

## Performance

- **Sorting.** Every `simulation.sort_interval` steps (default 8), particles are sorted by grid
  cell with a CUB radix sort. Their creation index is kept in `Particles::id`, so snapshots,
  probes and PLY files keep a stable order.
- **Warp-reduced P2G.** Lanes of a warp whose particles share a stencil base node sum their
  contributions with shuffles, and one lane issues the atomics.
- **Effect.** Together these made MLS-MPM 2–4.4× faster and PB-MPM 1.6–2.9× faster above 50k
  particles, without changing results.
- **Profiling.** `--no-profile` (in `mpm_run`) removes the per-step synchronisation that the
  phase timers add. Nsight Systems (`nsys profile --trace=cuda`) works as is. Nsight Compute
  needs GPU performance-counter access, which on Windows is an admin setting.

## Source layout

```
src/core/                 simulation library (mpm_core), templated on the dimension
  simulation.h            dimension-agnostic entry point (Simulation::create, step, download)
  params.h                SimParams, MaterialParams, solver/model enums and support matrix
  state.h                 particle and grid storage (structure of arrays)
  particleSort.*          cell sorting of the particle arrays
  constitutive/           kinematics, plasticity, hyperelastic energies and stresses (all solvers)
  solvers/                Solver interface, shared GridTransfer, colliders, profiler
    pbmpm/                PB-MPM: constraint projection, its kernels
    mls/                  explicit MLS-MPM: stress evaluation, its kernels
src/scene/                TOML scene files -> Simulation (mpm_scene)
src/io/                   metrics, PLY snapshots, build information (mpm_io)
src/apps/mpm_run/         headless runner
src/apps/viewer/          Vulkan + ImGui viewer (Vulkan context, CUDA interop, renderer, UI, shaders/)
scenes/                   scene files; scenes/bench/ holds the benchmark scenes
bench/                    benchmark suites (paper.toml)
tools/                    bench.py, plot_runs.py, screenshots.py
tests/                    Catch2 tests ([gpu] tag needs a CUDA device; CTest label gui opens a window)
docs/                     conventions, solver architecture, benchmarks, README images
conan/profiles/           Conan profile for MSVC
```

## Documentation

| Document | Content |
|---|---|
| [docs/CONVENTIONS.md](docs/CONVENTIONS.md) | Units, axes, grid layout, particle state, matrices, time stepping, reproducibility, coding rules |
| [docs/SOLVERS.md](docs/SOLVERS.md) | How the solver families share code; where new solvers and models go; deferred designs (stable Neo-Hookean, implicit MPM) |
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md) | Benchmark scenes, summary columns, results, profile |
| [scenes/README.md](scenes/README.md) | Scene file reference |
| [CLAUDE.md](CLAUDE.md) | Working notes for coding agents: build commands, pitfalls, where things are |

## Status and roadmap

**Done:**
- Conan + CMake build.
- One dimension-generic core for 2D and 3D.
- Scene files, headless runner and metrics.
- Shared material and grid code, with PB-MPM and explicit MLS-MPM on top.
- Vulkan + ImGui viewer.
- Benchmark suite.
- Cell-sorted, warp-reduced P2G.

**Next:**
- Implicit MPM.
- The stable Neo-Hookean model.
- The XPB-MPM solver itself: compliance-based constraints on the PB-MPM structure, sharing
  the Lamé parameters with MLS-MPM.

### History

This repository is a fork of [aurogr/CUDA_PB-MPM](https://github.com/aurogr/CUDA_PB-MPM), a
CUDA implementation of PB-MPM. The original went through three versions, each tagged:
- a 2D explicit MPM solver with an OpenGL viewer (`legacy-explicit`);
- 2D PB-MPM (`legacy-2d`);
- 3D PB-MPM (`legacy-3d`).

This fork unified them into the current codebase. The legacy scenes and a GPU regression test
(`tests/test_legacy_scenes.cpp`) keep the original PB-MPM behaviour reproducible.

The git remotes are `origin` = `ivalduan/xpb-mpm` (this fork) and `upstream` =
`aurogr/CUDA_PB-MPM`.
