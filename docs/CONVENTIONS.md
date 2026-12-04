# Conventions

Rules that the 2D/3D refactor and every solver should follow. If a change needs to break one, update this file in the same commit.

## Units

- All scene inputs and outputs use SI units: metres, seconds, kilograms, pascals.
- Grid spacing `dx` is a scene parameter (metres). Kernels may work in grid-index space internally (positions divided by `dx`), but any value leaving the solver (positions, velocities, energies, metrics) is converted back to SI.
- Gravity is an acceleration vector in m/s², applied unchanged. It is never scaled by the grid resolution. (The legacy code scaled it by `Y_GRID`, so 2D and 3D runs used different effective gravity.)
- Density is a per-material parameter in kg/m³. Particle mass is `density * volume0`, where `volume0 = (dx / particles_per_cell_axis)^D` unless the scene sets it.

## Axes and dimension

- Right-handed, Y up. Gravity defaults to `(0, -9.81[, 0])`.
- 2D runs in the x–y plane.
- The dimension `D` (2 or 3) is a template parameter of the core types (`Vec<D>`, `Mat<D>`, `Grid<D>`, `Particles<D>`). Both are compiled into the same binary; the scene chooses at runtime.

## Rotations

- Orientations are Euler angles applied as R = Rz * Ry * Rx (x first). 2D uses the z angle only.
- Scene files give angles in degrees; the C++ API uses radians.

## Grid

- The grid covers `[0, n_cells * dx]` on each axis, with `n_cells + 1` nodes per axis. Node `i` sits at `i * dx`.
- Linear node index, x fastest: `idx = x + nx * (y + ny * z)`, where `nx = n_cells_x + 1`, etc.
- The default interpolation kernel is the quadratic B-spline (3 nodes per axis). Particles must stay at least 1.5 cells away from the domain edge so the stencil stays in bounds.

## Particle state

- Canonical state that every solver reads and writes: position `x`, velocity `v`, affine matrix `C` (APIC/MLS), deformation gradient `F`, material id, and material-specific auxiliary state (e.g. `Fp` for snow, `J` for water).
- Scenes always specify initial **velocity**. Solvers that work in displacement form (PB-MPM, XPB-MPM) convert internally (`Δx = v * dt`) and convert back at the end of a step.
- Storage is structure-of-arrays, one set of arrays for all particles. Material-specific behaviour is chosen by material id plus a per-material parameter table, not by separate particle systems.
- Particle order on the device is not stable: the arrays are re-sorted by grid cell every `sort_interval` steps (`core/particleSort.h`), so a particle's array index changes. Its creation index is `Particles::id`. `Simulation::download` returns particles in creation order, so snapshots, probes and PLY files keep one order for the whole run. Device code must not keep particle indices across steps. Per-particle scratch buffers that solvers keep from one step to the next would have to be permuted too; today's solvers rebuild theirs every step.

## Materials and solvers

- Materials are described physically (density, Young's modulus, Poisson's ratio, bulk modulus, plasticity limits), independent of the solver. Solver-specific knobs (PB-MPM relaxation, elasticity ratio) are kept separate and named as such.
- Each solver declares which material models it implements (`solverSupports`). A scene that combines a solver with a model it does not implement is an error at load time, never a silent fallback.
- Shared constitutive code (`core/constitutive/`) has no solver knowledge. Solver-specific material code lives with its solver. See [SOLVERS.md](SOLVERS.md).
- 2D elasticity is plane strain.

## Matrices

- Row-major storage, `mIJ` = row I, column J. Vectors are columns, so `M * v` is the usual product.
- `F` maps rest-space to world-space. Updates use `F_new = (I + dt * ∇v) * F`; in displacement form the equivalent is `F_new = (I + D) * F`.
- SVD returns `F = U * diag(Σ) * Vᵀ`, with `U` and `V` proper rotations (det = +1). A reflection, if any, goes into the smallest singular value as a sign.

## Time stepping

- The simulation advances by a fixed `dt` (or a CFL-limited `dt` when the scene asks for it). It never reads the wall clock.
- Explicit solvers are stable only for `dt` below roughly `dx / c`, where `c` is the fastest elastic wave speed. Scenes above that limit load with a warning, which `mpm_run` records in the manifest.
- Real-time pacing (accumulators, max substeps per frame) belongs to the viewer only, so a headless run with the same scene and seed gives the same sequence of steps.

## Reproducibility

- All random sampling uses an explicit seed from the scene (`std::mt19937` or equivalent). No `rand()`, no function-local `static` state.
- Float `atomicAdd` in P2G makes results vary slightly between runs. Comparisons that need identical results use deterministic mode (`simulation.deterministic`), which accumulates P2G in fixed point; otherwise report run-to-run variance.
- Each headless run writes a manifest: git commit, scene file with overrides applied, GPU name, CUDA version, seed.
- Scene inputs (bodies, emitters) carry their own seeds, so a scene file fully determines the initial state.

## Code

- Every CUDA API call and kernel launch is checked (`CUDA_CHECK`, plus a check after launches in debug builds).
- GPU memory is owned by RAII types. No raw `cudaMalloc`/`cudaFree` pairs in classes that can be copied.
- The core libraries do not include graphics headers. The viewer reads simulation state through a read-only view interface.

## Branches

- Remotes: `origin` is the fork `ivalduan/xpb-mpm`, `upstream` is `aurogr/CUDA_PB-MPM`.
- `main` is the working branch during the refactor. A PR from the fork to `upstream/main` follows once the build and the 2D/3D core are stable.
- Legacy states are tagged: `legacy-2d` (2D PB-MPM), `legacy-3d` (3D PB-MPM, the starting point of the refactor), `legacy-explicit` (2D explicit MPM).
