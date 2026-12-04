# CLAUDE.md

Working notes for coding agents in this repository. [README.md](README.md) is the user-facing
overview. [docs/CONVENTIONS.md](docs/CONVENTIONS.md), [docs/SOLVERS.md](docs/SOLVERS.md) and
[docs/BENCHMARKS.md](docs/BENCHMARKS.md) hold the design rules, the solver architecture and the
measured results. Read the relevant one before changing that area. Directory-specific notes
are in [src/core/CLAUDE.md](src/core/CLAUDE.md) and
[src/apps/viewer/CLAUDE.md](src/apps/viewer/CLAUDE.md).

## What this is

This is the CUDA research codebase for a paper on XPB-MPM, an extended position-based
material point method.

**Today it has:**
- two solvers, PB-MPM and explicit MLS-MPM, on a shared dimension-generic core (2D and 3D);
- TOML scenes;
- a headless runner with metrics;
- a Vulkan + ImGui viewer;
- a benchmark suite.

**Not started, by the user's choice:** implicit MPM, the stable Neo-Hookean model, and the
XPB-MPM solver itself. Their designs are in docs/SOLVERS.md under "Deferred work". Don't start
them unless asked.

## Environment

- Windows 11, MSVC 14.44 (VS 2022), CUDA 13.5, an RTX 5060 Laptop GPU (sm_120), Conan 2,
  CMake 4.x with Ninja Multi-Config, and uv for the Python tools.
- **`CUDA_PATH` is set machine-wide but may be missing from the agent's shell.** Set it before
  building.
- **No Vulkan SDK is installed, and none is needed.** Conan provides volk, the Vulkan headers,
  glslang and ImGui. The validation layer is therefore unavailable.
- **Nsight is installed but not on PATH:**
  - Nsight Systems: `C:\Program Files\NVIDIA Corporation\Nsight Systems 2026.5.2\target-windows-x64\nsys.exe`.
  - Nsight Compute: `C:\Program Files\NVIDIA Corporation\Nsight Compute 2026.4.0\ncu.bat`.
    It fails with ERR_NVGPUCTRPERM, because counter access needs an admin setting.

## Build and test

Build from PowerShell. `conanbuild.ps1` does **not** set up MSVC correctly, so go through `cmd`
and `conanbuild.bat`:

```powershell
$env:CUDA_PATH = [Environment]::GetEnvironmentVariable('CUDA_PATH','Machine'); $env:PATH = "$env:CUDA_PATH\bin;$env:PATH"
cmd /c "call build\generators\conanbuild.bat >nul 2>&1 & cmake --build --preset conan-release 2>&1"
ctest --preset conan-release            # -LE gui skips the viewer tests (they open a window)
```

- **Debug:** use `conan-debug` for both the build and ctest presets. Build and test both
  configurations before committing C++ changes.
- **After a CMakeLists change**, add `cmake --preset conan-default` inside the `cmd /c "..."`
  before the build.
- **After a `conanfile.py` change**, run
  `conan install . -pr:a conan/profiles/msvc -s build_type=Release --build=missing`, then the
  same with `-s build_type=Debug`.
- **If a configure fails halfway,** CMake can cache an empty `CMAKE_CXX_FLAGS`. Builds then fail
  with C4530 or toml++ "operator= ambiguous" errors. Delete `build/CMakeCache.txt` and configure
  again.
- **The build should stay warning-free.** Filter the output for `error|warning`.
- **Tests:** there are 48 CTest tests, the Catch2 cases plus the `mpm_run` and viewer smoke
  tests. Catch2 tags: `[gpu]` needs a device, `[determinism]`, `[mls]`, `[sort]`, `[scene]`.
  Run a subset with `build\bin\Release\mpm_tests.exe "[sort]"`.
- **The legacy regression test** (`tests/test_legacy_scenes.cpp`) guards the original PB-MPM
  behaviour. Don't loosen its tolerances to make a change pass.

## Checking work visually

The viewer can render without interaction:

```
build\bin\Release\mpm_viewer.exe scenes\bench\cantilever_3d.toml --frames 90 --hide-ui --color speed --screenshot <scratch>\shot.png
```

Then read the PNG.
- The viewer runs in real time, so 50–60 frames is about 1 s of simulated time.
- It reacts to keys (C, H, R, ...) whenever its window has focus. If a screenshot shows an
  unexpected colour mode or panel state, rerun it before suspecting the code.
- `uv run tools/screenshots.py` regenerates the README images in `docs/images/`.

## Benchmarks

- `uv run tools/bench.py bench/paper.toml` runs all cases in about 6 minutes.
  `--case <name>` runs one case, `--report-only` redoes the figures, and `--force` reruns cached
  runs.
- Outputs go to `bench_out/` (gitignored).
- After a change that affects performance or physics, rerun the affected cases and update
  docs/BENCHMARKS.md. Copy the figures used by the README into `docs/images/bench_*.png`.
- When timing, use `--no-profile` runs. The phase profiler synchronises every step, which
  distorts small runs.
- Laptop GPU timings vary by 10–20% between runs: repeat measurements before drawing
  conclusions.

## Rules that are easy to break

- **Units are SI everywhere** (docs/CONVENTIONS.md). If a change breaks a convention, update
  that file in the same commit.
- **Materials are physical; solvers declare what they support.** `solverSupports` in
  `src/core/params.h` lists the models each solver implements. An unsupported pairing is a
  load-time error, never a fallback.
- **Particle order on the device is not stable,** because the arrays are re-sorted by cell.
  Use `Particles::id`. `Simulation::download` returns particles in creation order.
- **Deterministic mode must stay bit-identical for any `sort_interval`.**
  `tests/test_particle_sort.cpp` enforces this.
- **Every scene must parse.** A test parses every file in `scenes/`, recursively. Unknown scene
  keys are errors. When you add a key, document it in `scenes/README.md`.
- **The core libraries stay graphics-free.** No graphics headers in `src/core`, `src/scene`
  or `src/io`.

## Shell pitfalls

- **Escapes in Git Bash heredocs.** Inside a Bash heredoc that feeds Python (`<<'EOF'`), `\\`
  arrived in Python as a single `\`. A `\n` meant for C++ source then became a real newline and
  broke string literals.
  - For text containing backslashes, use the Edit/Write tools.
  - Or build the backslash in Python with `chr(92)`.
- **Line endings.** The repository uses LF. Python on Windows writes CRLF unless you pass
  `newline='\n'` to `open()`. Check with `file <path>` or `git diff`.
- **Background runs.** Long runs, such as the benchmark suite, should run in the background.
  Don't rebuild while one is running: the executable is locked.

## Git

- Remotes: `origin` = `ivalduan/xpb-mpm` (the fork), `upstream` = `aurogr/CUDA_PB-MPM`.
  Never push to `upstream`.
- Work happens on `main`. Commit each finished task with a descriptive message (see `git log`)
  ending with the `Co-Authored-By` trailer from the session's attribution instructions.
- Push to `origin` only when the user asks.
- Legacy tags: `legacy-explicit`, `legacy-2d`, `legacy-3d`.

## Where things are

| Task | Start in |
|---|---|
| New material model | `src/core/constitutive/` and `params.h`; recipe in docs/SOLVERS.md "Adding things" |
| New solver | `src/core/solvers/<name>/`, register it in `makeSolver` (`simulationImpl.cu`) and in `solverSupports`, scene parsing in `src/scene/scene.cpp` |
| Scene keys | `src/scene/scene.{h,cpp}`, `scenes/README.md`, tests in `tests/test_scene.cpp` and `tests/test_bench_features.cpp` |
| Metrics or run outputs | `src/io/metrics.*`, `src/apps/mpm_run/main.cpp`; check script `tests/check_run_outputs.cmake` |
| Grid transfer and performance | `src/core/solvers/gridTransfer.cu`, `src/core/particleSort.*` |
| Viewer | `src/apps/viewer/` (see its CLAUDE.md) |
| Benchmarks | `scenes/bench/`, `bench/paper.toml`, `tools/bench.py` |
