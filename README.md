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
with a Conan + CMake build. Next: scene files and headless runs, more solvers (explicit, implicit,
XPB-MPM) and a Vulkan viewer with ImGui.

## Building

### Prerequisites
- Visual Studio 2022 with the "Desktop development with C++" workload
- CUDA Toolkit 12.8 or newer (13.x recommended; Blackwell GPUs need ≥ 12.8)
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
- `legacy_viewer.exe`: the OpenGL viewer, kept until the Vulkan viewer replaces it
- `mpm_tests.exe`: unit tests and the GPU regression test against the legacy solver

### Running the viewer
```
legacy_viewer --dim 2 --material 2          # 2D elastic ball
legacy_viewer --dim 3 --material 0 --emitter # 3D water ball plus a water jet
```
Options: `--dim 2|3`, `--material 0|1|2` (water, snow, elastic), `--emitter`, `--no-ball`, `--paused`.

## Source layout
- `src/core/`: simulation library (`mpm_core`). Math, particle and grid state, colliders and the
  PB-MPM solver, templated on the dimension and compiled for both 2D and 3D. `simulation.h` is
  the dimension-agnostic entry point.
- `src/scenes/`: the hard-coded legacy scenes (`mpm_scenes`), until scene files arrive.
- `src/apps/legacy_viewer/`: OpenGL viewer.
- `tests/`: Catch2 tests. GPU tests are tagged `[gpu]`.

### Python launcher
The PySide6 launcher starts `build/bin/Release/legacy_viewer.exe` and lets you change parameters while it runs:
```
uv run --with PySide6 gui/launcher.py
```

See [docs/CONVENTIONS.md](docs/CONVENTIONS.md) for units, layout and coding conventions.
