# CUDA PB-MPM
Position Based Material Point Method solver from EA Siggraph 2024 paper done with CUDA.

## Development roadmap
### Phase 1. Explicit MPM
The first phase of the project is understanding the logic behind MPM. For that, we have a 2D CUDA solver and a simple visualizer with OpenGL.

### Phase 2. 2D PB-MPM
We have left the pure explicit MPM solution on a branch, and moved to a PB-MPM CUDA solver, again with a simple visualizer with OpenGL.

### Phase 3. 3D PB-MPM
With Snow, Water and Elastic working for PB-MPM, we have left the 2D code on a branch and switched to a 3D solver.

### Phase 4. One codebase for 2D and 3D (current phase)
The solver is templated on the dimension and both 2D and 3D are built into the same binaries,
with a Conan + CMake build. Scenes are TOML files that run headless (with metrics for
comparisons) or in the viewer. PB-MPM and explicit MLS-MPM share the material and grid code;
an interactive Vulkan + ImGui viewer reads particles straight from CUDA, and a benchmark suite
measures accuracy (against beam theory), conservation and cost. Particles are sorted by cell for
a warp-reduced P2G. Next: implicit MPM and XPB-MPM.

## Building

### Prerequisites
- Visual Studio 2022 with the "Desktop development with C++" workload
- CUDA Toolkit 12.8 or newer (13.x recommended; Blackwell GPUs need ≥ 12.8)
- For the viewer, a GPU driver with Vulkan 1.3 (any recent NVIDIA driver). The Vulkan SDK is
  not needed: Conan provides the headers, volk and the shader compiler. Install the SDK only
  for the validation layer (`mpm_viewer --validation`).
- Conan 2, CMake ≥ 3.25 and Ninja. One way to install them, without admin rights:
  ```
  uv tool install conan
  uv tool install cmake
  uv tool install ninja
  conan profile detect
  ```

### One-shot build
Installs dependencies, configures, builds and runs the tests:
```
conan build . -pr:a conan/profiles/msvc -s build_type=Release --build=missing
```

### Day-to-day workflow
Install dependencies once per configuration (again only when `conanfile.py` changes):
```
conan install . -pr:a conan/profiles/msvc -s build_type=Release --build=missing
conan install . -pr:a conan/profiles/msvc -s build_type=Debug   --build=missing
```
This writes `CMakeUserPresets.json`. Then, from a shell that has the MSVC environment
(a Developer PowerShell, or run `build\generators\conanbuild.ps1` first):
```
cmake --preset conan-default
cmake --build --preset conan-release
ctest --preset conan-release
```
VS Code's CMake Tools picks up the same presets and sets up the MSVC environment itself.

Executables are written to `build/bin/<Config>/`:
- `mpm_run.exe`: runs a scene headless and records metrics
- `mpm_viewer.exe`: the interactive Vulkan + ImGui viewer
- `mpm_tests.exe`: unit tests and the GPU regression test against the legacy solver

## Running scenes
Scenes are TOML files in [scenes/](scenes/); [scenes/README.md](scenes/README.md) documents the format.

Headless, for measurements:
```
mpm_run scenes/elastic_drop_3d.toml -o runs/drop --set solver.iterations=12
mpm_run scenes/neohookean_drop_3d.toml -o runs/drop_mls      # explicit MLS-MPM
mpm_run scenes/legacy_2d.toml --end-time 1 --snapshot-interval 0.02 --deterministic
```
Each run directory holds `manifest.json` (scene, overrides, git revision, GPU, CUDA versions,
timings), `scene.toml` (the scene with overrides applied, so `mpm_run runs/drop/scene.toml`
repeats the run), `metrics.csv` (kinetic, gravitational and elastic energy, momenta, bounds,
volume ratio J, GPU time per solver phase and probe positions over time) and, with a snapshot
interval, `snapshots/*.ply`. A run whose values become NaN or infinite stops with status
`diverged` in the manifest and exit code 3.

`--deterministic` (or `simulation.deterministic = true`) makes runs bitwise reproducible at
roughly 10% extra cost; without it, float atomics make repeated runs differ slightly.

Benchmark suite (standard scenes in `scenes/bench/`, sweeps, summary table and figures; see
[docs/BENCHMARKS.md](docs/BENCHMARKS.md) for the cases and current results):
```
uv run tools/bench.py bench/paper.toml
```

Comparing runs in figures (PNG + PDF, plus a CSV of the plotted timings):
```
uv run tools/plot_runs.py runs/it3 runs/it6 runs/it12 --label "3 it" --label "6 it" --label "12 it" -o figures/iterations
```

Interactively:
```
mpm_viewer scenes/elastic_ramp_3d.toml
mpm_viewer scenes/legacy_2d.toml --set bodies.0.material=elastic --set emitters.0.enabled=true
```
The panel on the left picks scene files, runs, pauses and single-steps, edits dt, PB-MPM
iterations, material parameters and emitters while the simulation runs, colours particles by
material, speed or volume ratio J, and shows frame rate, steps per second and (when enabled)
GPU time per solver phase. Edits apply to the running simulation; Reload restores the file.

| Input | Action |
|---|---|
| Left drag | Orbit (3D), pan (2D) |
| Right or middle drag, Shift + left drag | Pan |
| Wheel | Zoom |
| Space / N | Play–pause / single step |
| R | Reload the scene |
| C | Cycle the colour mode |
| F | Reset the camera |
| H | Hide the panel |
| P | Save a screenshot to `screenshots/` |

Figures can be rendered without interaction:
```
mpm_viewer scenes/neohookean_drop_3d.toml --frames 240 --hide-ui --color speed --screenshot figures/drop.png
```

## Source layout
- `src/core/`: simulation library (`mpm_core`), templated on the dimension and compiled for both
  2D and 3D. `simulation.h` is the dimension-agnostic entry point.
  - `constitutive/`: energies, stresses, plasticity; shared by all solvers.
  - `solvers/`: the solver interface, the shared grid transfer, and one folder per solver
    (`pbmpm/`, `mls/`). See [docs/SOLVERS.md](docs/SOLVERS.md).
- `src/scene/`: scene files to simulations (`mpm_scene`).
- `src/io/`: run outputs: metrics, PLY snapshots, build information (`mpm_io`).
- `src/apps/mpm_run/`: headless runner.
- `src/apps/viewer/`: Vulkan + ImGui viewer. CUDA writes particles into Vulkan buffers
  through external memory (`interop.*`); shaders in `shaders/` are compiled to SPIR-V at
  build time and embedded in the executable.
- `scenes/`: scene files (`scenes/bench/`: benchmark scenes). `bench/`: benchmark suites.
  `tools/`: benchmark runner and analysis scripts.
- `tests/`: Catch2 tests. GPU tests are tagged `[gpu]`; tests that open a window are labelled
  `gui` in CTest (`ctest --preset conan-release -LE gui` skips them).

See [docs/CONVENTIONS.md](docs/CONVENTIONS.md) for units, layout and coding conventions.
