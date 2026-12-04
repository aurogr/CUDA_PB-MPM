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
- **Implicit MPM.** Deferred; see [Deferred work](#deferred-work).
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

## Deferred work

Planned, but not scheduled yet. These notes record the design so that the work can start
without re-deriving it.

### Stable Neo-Hookean model

**Why.** The `neo_hookean` model is the classic compressible form with a `μ log J` term. It
is undefined when J ≤ 0, so `hyperelastic.h` clamps J at `kNeoHookeanMinJ = 1e-3`. The
stable form of Smith, de Goes & Kim 2018 ("Stable Neo-Hookean Flesh Simulation") is defined
for inverted elements. It is also exactly the energy behind the XPBD continuum constraints
of Macklin & Müller 2021 ("A Constraint-based Formulation of Stable Neo-Hookean
Materials"), so it is the model that both solver families can share for the paper's
comparison.

**Energy.** We use the form without the log barrier, which is the one the XPBD constraints
reproduce:

```
Ψ(F) = μ/2 (I_C − D) + λ'/2 (J − α)²,    I_C = tr(FᵀF),  α = 1 + μ/λ'
P(F) = μ F + λ' (J − α) cof(F)
```

- **α** makes the rest state stress-free: P(I) = μI + λ'(1 − α)I = 0.
- **λ' is not the Lamé λ.** At F = I this energy linearises to Lamé parameters
  (μ, λ' − μ). To match the scene's E and ν, use λ' = λ + μ, so α = 1 + μ/(λ + μ). (Smith
  et al. give λ' = λ + 5μ/6 and μ' = 4μ/3 for their variant with the log(I_C + 1) term; we
  don't use that one.)
- **2D** uses plane strain like the other models: the same formulas with D = 2.
- **XPBD mapping.** The hydrostatic constraint C_H = J − α has compliance 1/λ'; the
  deviatoric constraint C_D = √I_C has compliance 1/μ. Then ½ C²/compliance summed over
  both equals Ψ up to a constant, which is the check named under XPB-MPM above.

**Where it goes.**
1. `hyperelastic.h`: `stableNeoHookeanEnergy`, `…Piola` and `…Kirchhoff`, plus a helper
   for (λ', α) from `Lame`. Reuse `cofactor<D>`.
2. `params.h`: `MaterialModel::StableNeoHookean`. Add it to `modelName` and
   `solverSupports` (MLS now; PB-MPM only once its XPBD constraints exist).
3. `elasticity.h`: add it to the dispatch.
4. `scene.cpp`: model name `stable_neo_hookean`; `render.cpp`: a palette entry.
5. `tests/test_constitutive.cpp`:
   - add the model to the finite-difference P test and the rotation test;
   - check that P(I) = 0;
   - check the linearisation: the second difference of Ψ at I matches
     2μ ε:ε + λ (tr ε)²;
   - check that Ψ and P are finite for an inverted F (det F < 0).
6. A scene that compares it with `neo_hookean` under MLS. They should agree at small strain
   and differ under strong compression.

Decide when doing it: whether to keep the classic `neo_hookean` model as well. It costs
nothing, and it is the form most MPM papers report against.

### Implicit MPM

**Why.** Explicit MLS-MPM is limited to dt ≲ dx/c (measured: stable at 1.1·dx/c). For stiff
elastic materials, the paper needs a force-based solver that takes PB-MPM-sized steps, to
compare the two families at equal dt.

**Method.** Backward Euler on grid velocities, written as an optimisation (Gast et al. 2015,
"Optimization Integrator for Large Time Steps"; Stomakhin et al. 2013 for the snow
treatment):

```
v* = argmin_v  Σ_i m_i/2 |v_i − v̂_i|²  +  Σ_p V₀ Ψ(F_p(v))
v̂_i = P2G velocity + g·dt
F_p(v) = (I + dt ∇v_p) F_pⁿ,   ∇v_p = 4/dx² Σ_i w_ip v_i (x_i − x_p)ᵀ   (MLS gradient)
```

- **Newton–PCG** with a Jacobi (mass-plus-diagonal) preconditioner and a backtracking line
  search on the objective. Start from the explicit prediction v̂. Stop when the residual
  norm, scaled by the mass, falls below a tolerance.
- **Matrix-free Hessian-vector product.** It reuses the shared transfer pattern:
  1. gather δv to the particles as δ∇v (the gather's A term);
  2. δF = dt δ∇v Fⁿ; δP = dP(F; δF);
  3. scatter −dt V₀ (4/dx²) δP Fⁿᵀ back to the nodes, which is the same fold as
     `stressKernel`;
  4. add m_i δv_i.

  Step 3 needs a scatter variant that accumulates without dividing by the node mass, so
  `GridTransfer` should grow a raw accumulate/gather API instead of a second copy of the
  stencil code.
- **Colliders** become Dirichlet constraints: project the collider nodes out of the search
  direction and the residual (a filtered PCG), so they don't overshoot. Sticky nodes are
  zeroed; sliding nodes remove only the normal component.
- **Plasticity** stays outside the solve. Snow uses the elastic Fₑ inside Ψ during Newton,
  then the existing return mapping runs in the integrate kernel (Stomakhin 2013). Water
  uses Ψ(J) with J from the same F update.
- **Determinism.** Reductions (dot products, norms) must be reproducible in deterministic
  mode: either a fixed-order tree reduction or the fixed-point accumulation the transfer
  already uses.
- **Active nodes.** Run the CG vectors over a compacted list of nodes with mass, not the
  full dense grid.

**Prerequisite: the stress differential.** Add dP(F; δF) next to each P in
`hyperelastic.h`:

| Model | dP(F; δF) |
|---|---|
| Fluid | from τ = K J (J − 1) I: dJ = J tr(F⁻¹ δF) |
| Classic Neo-Hookean | μ δF + (μ − λ log J) F⁻ᵀ δFᵀ F⁻ᵀ + λ tr(F⁻¹ δF) F⁻ᵀ |
| Stable Neo-Hookean | μ δF + λ' (cof(F) : δF) cof(F) + λ' (J − α) d cof(F; δF), where d cof is linear in δF (in 2D a constant rotation; in 3D built from cross products of the columns of F) |
| Fixed corotated | needs δR from the polar decomposition (Stomakhin et al. 2012 technical report, "Energetically Consistent Invertible Elasticity") |

Test each against a finite difference of P, and check that the Hessian is symmetric:
⟨dP[A], B⟩ = ⟨A, dP[B]⟩.

**Where it goes.**
- `solvers/implicit/implicit.{h,cu}`: `ImplicitSolver<D>` with `SolverType::Implicit`
  (scene name `implicit`).
- Solver parameters under `[solver]`: Newton and CG tolerances and iteration caps.
- The supported set is the same as MLS.
- The CFL warning in `scene.cpp` applies only to `mls`.

**Metrics and timing.**
- Add a `Solve` profiler phase between P2G and G2P, so Grid stays comparable.
- Add per-step `newton_iters` and `cg_iters` columns to `metrics.csv`, empty for the other
  solvers.

**Validation.**
- Free fall matches M·g·t, as for MLS.
- At dt below the explicit limit, trajectories approach MLS-MPM.
- `neohookean_drop_3d` runs stably at 5–10× the explicit dt.
- Energy only decreases (backward Euler is dissipative): report the dissipation against dt
  in the paper, rather than treating it as a bug.
