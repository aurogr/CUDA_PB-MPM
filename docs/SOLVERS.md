# Solvers and materials

How the solver families share code, and where new solvers and material models go.

## Two families, one material description

A material is described once, physically, in the material table (`MaterialParams`):

- density;
- Young's modulus E and Poisson's ratio ν (or a bulk modulus for fluids);
- plasticity limits;
- the model (`water`, `snow`, `fixed_corotated`, `neo_hookean`).

The two solver families then enforce that material in different ways:

| | Force-based (MLS-MPM; implicit MPM next) | Position-based (PB-MPM; XPB-MPM later) |
|---|---|---|
| Per-particle material kernel | Evaluates stress τ = P Fᵀ from an energy density Ψ(F) | Projects constraints on the step's displacement gradient |
| Uses from the model | Ψ, P = ∂Ψ/∂F (and dP for implicit) | Constraint functions C(F), their gradients, compliance |
| Grid field | Velocity (m/s) | Displacement per step (m) |
| Iterations | One pass (explicit) or Newton (implicit) | Projection / transfer loop |

So the shared part is the material description, not the kernels. The rest of this note is
about where each piece of code lives.

## What is shared

| Code | Content | Used by |
|---|---|---|
| `core/constitutive/kinematics.h` | F ← (I + L) F, fluid J update | all solvers |
| `core/constitutive/plasticity.h` | Snow return mapping and hardening | all solvers |
| `core/constitutive/hyperelastic.h` | Lamé parameters, Ψ, P, τ for fixed corotated, Neo-Hookean, fluid EOS | force-based solvers, metrics; XPBD for compliance and energy checks |
| `core/constitutive/elasticity.h` | Per-model dispatch of Ψ, τ and the state update | force-based solvers, metrics |
| `core/solvers/gridTransfer.h` | Scatter, node update with colliders, gather of an affine field (a, A); fixed-point deterministic mode | all solvers |
| `core/solvers/collision.h` | Grid-node and particle collider responses | all solvers |
| `core/solvers/solver.h` | `Solver<D>` interface, phase profiler | all solvers |

The grid transfer is written for any field that a particle carries as a vector plus an
affine matrix:

```
scatter:  m_i u_i = Σ_p w_ip m_p (a_p + A_p (x_i − x_p))
nodes:    u_i = (m_i u_i) / m_i + increment, then collider projection at x_i + lookahead · u_i
gather:   a_p = Σ_i w_ip u_i,  A_p = 4/dx² Σ_i w_ip u_i (x_i − x_p)ᵀ
```

- **MLS-MPM:** `a = v`, `A = C − dt V₀ (4/dx²) τ / m`. The stress is folded into the affine
  term. The node update adds `increment = g·dt` and uses `lookahead = dt`.
- **PB-MPM:** `a = Δx`, `A = D`. The node update adds no increment and uses `lookahead = 1`;
  gravity enters the next step's displacement instead.

Because the transfer, collisions and deterministic accumulation are the same code, a
comparison between solvers measures the solvers, not differences in plumbing.

## What is per family

Each solver owns:

- its material kernel;
- its integrate kernel;
- any scratch state it needs.

For the current solvers:

| Solver | Material kernel | Scratch state |
|---|---|---|
| `solvers/mls/` | `stressKernel` evaluates τ through `elasticity.h` | The affine buffer |
| `solvers/pbmpm/` | `constraints.h` projects the step's displacement gradient. It also keeps PB-MPM's own constraint models (the `elastic` shape/volume blend) and its own stabilisation (singular-value clamping). | Displacements and displacement gradients for the step |

Solvers declare which models they implement (`solverSupports` in `params.h`). Scenes that
combine a solver with a model it does not implement fail when they are loaded, naming the
material.

## Adding things

- **A new energy-based model.**
  1. Write Ψ, P and τ in `hyperelastic.h`, and test P against a finite-difference gradient of
     Ψ in `tests/test_constitutive.cpp`.
  2. Add the model to the dispatch in `elasticity.h`.
  3. Enable it in `solverSupports`.

  Every force-based solver and the energy metric then support it.
- **Implicit MPM.** It needs the stress differential dP(F; δF) next to each P in
  `hyperelastic.h`. Its Newton/PCG solve runs on the grid between scatter and gather, and
  reuses the same transfer.
- **XPB-MPM (context only, not part of the current work).**
  - Constraint functions of F, with gradients, go in a sibling of
    `solvers/pbmpm/constraints.h`. An example is the hydrostatic and deviatoric pair of
    Macklin & Müller 2021 for Neo-Hookean.
  - Compliance comes from the same Lamé parameters, so a scene runs unchanged under either
    family.
  - Lagrange multipliers are per-particle scratch state owned by that solver.
  - The equivalence Ψ = C²/(2α) can be checked against `hyperelastic.h`, and the energy
    metric then compares the two families on the same quantity.

## Metrics and timing

- **Elastic energy.** `metrics.csv` reports the stored elastic energy Σ V₀ Ψ only when the
  solver applies forces derived from Ψ. For PB-MPM the column is empty, because its
  constraints have no energy, and total energy is kinetic plus gravitational.
- **Timing.** Solver phases are timed as Material, P2G, Grid, G2P and Integrate in every
  solver. Material is the constraint projection in PB-MPM and the stress evaluation in
  MLS-MPM.
