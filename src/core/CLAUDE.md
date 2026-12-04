# src/core

The simulation library (`mpm_core`). Everything is templated on the dimension `D` and
explicitly instantiated for 2 and 3. Host/device helpers are marked `MPM_HD`.

## Layout

- `simulation.h` is the public, dimension-agnostic API.
- `simulationImpl.cu` is `SimulationImpl<D>`: particles, colliders, the sorter, the solver,
  `download` and the render export.
- `constitutive/` holds the physics shared by all solvers: kinematics, plasticity, and
  hyperelastic Ψ, P and τ, with the per-model dispatch in `elasticity.h`. It has no solver
  knowledge.
- `solvers/gridTransfer.*` is the shared P2G, node update and G2P for any affine field
  (a, A). MLS-MPM sends velocity through it, PB-MPM displacement.
- `solvers/collision.h` is used by all solvers. Sticky colliders hold nodes still and never
  push particles out.
- `solvers/pbmpm/` and `solvers/mls/` contain only each solver's own kernels.
- `particleSort.*` is the cell sort: CUB radix sort, then a permutation of every particle array.

## Adding a per-particle array

Any new field in `Particles<D>` (`state.h`) must be added in **all** of these places, or it
will be silently scrambled by the sort or come back in the wrong order:

1. `Particles::allocate`, and `ParticleView` if kernels need it.
2. `SimulationImpl::addParticles`: initialise it for the new particles.
3. `ParticleSorter::sort`: add a `permute(...)` call.
4. `SimulationImpl::download`, if it is exported: apply `toCreationOrder` to it.

Solver scratch arrays that persist from one step to the next would also need permuting.
Today's solvers rebuild theirs at the start of each step, so don't introduce persistent
scratch without handling the sort.

## The P2G kernel (`scatterKernel`)

- **Warp-level code.** It uses warp shuffles, ballots and `__all_sync`. Lanes must never
  return individually before the shuffles. Inactive lanes take part with zero contributions,
  and whole warps past the end exit together.
- **Block size.** `kBlock` (`launch.h`) must stay a multiple of 32.
- **Deterministic path.** Each contribution is converted to fixed point (`llrintf`) *before*
  the warp sum, so the sums are exact integers. If you change this, results will depend on
  the particle order and `[determinism]` tests will fail.
- **CUB on MSVC.** CUB needs `/Zc:preprocessor` for the host compiler. It is set for CUDA
  sources in the top-level `CMakeLists.txt`.

## Adding a material model or solver

Follow docs/SOLVERS.md "Adding things":
- Energy, stress and a finite-difference test go in `constitutive/` and
  `tests/test_constitutive.cpp`.
- Add the model to the dispatch in `elasticity.h`, and enable it in `solverSupports`
  (`params.h`).
- Give it a scene name in `src/scene/scene.cpp` (`parseModel`) and in `modelName`
  (`params.h`). The viewer colours by material index, so it needs no change.

A new solver implements `Solver<D>::step`, marks the profiler phases (Material, P2G, Grid,
G2P, Integrate), and reuses `GridTransfer`.
