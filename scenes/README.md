# Scene files

A scene is a TOML file describing one simulation. Run it headless with `mpm_run` or
interactively with `mpm_viewer`:

```
mpm_run scenes/elastic_drop_3d.toml --set solver.iterations=12 -o runs/drop_it12
mpm_viewer scenes/elastic_drop_3d.toml
```

All values are SI units (m, s, kg, Pa); angles are in degrees. Vectors have one component
per dimension. Unknown keys are errors, so a typo never goes unnoticed.

| Scene | What it shows |
|---|---|
| `legacy_2d.toml`, `legacy_3d.toml` | The scenes the legacy 2D and 3D apps hard-coded (regression reference). |
| `elastic_drop_2d.toml`, `elastic_drop_3d.toml` | An elastic ball thrown onto the floor: bounces, energy loss at contact. |
| `elastic_ramp_3d.toml` | An elastic block sliding down a ramp tilted 25° (rotated collider, friction). |
| `neohookean_drop_2d.toml`, `neohookean_drop_3d.toml` | The elastic drop with a Neo-Hookean ball under explicit MLS-MPM. |
| `bench/cantilever_2d.toml`, `bench/cantilever_3d.toml` | A beam clamped at one end sagging under gravity; a `tip` probe for comparison with beam theory. |
| `bench/twisting_bar_3d.toml` | A clamped bar released spinning about its axis: torsional oscillation. |
| `bench/two_balls_2d.toml`, `bench/two_balls_3d.toml` | Two balls colliding head-on without gravity or walls: momentum conservation. |

The `bench/` scenes are the standard benchmarks; [bench/paper.toml](../bench/paper.toml)
runs them as sweeps (see [docs/BENCHMARKS.md](../docs/BENCHMARKS.md)).

## Solvers and material models

| Model | Parameters | `pbmpm` | `mls` |
|---|---|---|---|
| `water` | `bulk_modulus` (mls), `viscosity`, `relaxation` (pbmpm) | volume constraint | weakly compressible, Ψ = K/2 (J − 1)² |
| `snow` | `youngs_modulus`, `poisson_ratio`, `crit_compression`, `crit_stretch`, `hardening` | corotated constraint | fixed corotated + Stomakhin plasticity |
| `elastic` | `elasticity_ratio`, `relaxation` | shape/volume constraint blend | not available (no energy) |
| `fixed_corotated` | `youngs_modulus`, `poisson_ratio` | not yet | hyperelastic |
| `neo_hookean` | `youngs_modulus`, `poisson_ratio` | not yet | hyperelastic |

Loading a scene that pairs a solver with a model it does not implement fails, naming the
material. Explicit `mls` runs need `dt` below about `dx / c`, with c the fastest elastic wave
speed, √((λ + 2μ) / ρ) (√(K / ρ) for water). Scenes above it load with a warning.

## Overrides

`--set path=value` changes a value before the scene is read; `mpm_run` records the overrides
in `manifest.json` and writes the resulting scene to `scene.toml`. Path segments index arrays
by position or by `name`:

```
--set simulation.deterministic=true
--set solver.iterations=8
--set materials.rubber.density=1100
--set bodies.0.velocity=[2.0,0.0,0.0]
--set bodies.0.material=snow      # bare words are strings
```

## Reference

```toml
name = "my_scene"              # default: file name
description = "..."

[simulation]
dim = 3                        # 2 or 3
cells = [64, 32, 32]           # grid cells per axis; domain = cells * dx, from the origin
# domain = [2.0, 1.0, 1.0]     # or the domain size (m), a whole number of cells: keeps the
                               #   domain fixed when a resolution sweep overrides dx
dx = 0.03125                   # cell size (m)
dt = 0.001                     # time step (s); the cap when explicit_cfl is set
explicit_cfl = 0.0             # mls: dt = min(dt, explicit_cfl * dx / c); 0 = use dt as given
gravity = [0.0, -9.81, 0.0]    # default
max_particles = 300000         # particle capacity, including emitted particles
grid_mass_threshold = 0.0      # kg; 0 = 1e-5 of a cell full of water
deterministic = false          # bitwise reproducible runs (fixed-point P2G, ~10% slower)
sort_interval = 8              # reorder particles by grid cell every N steps (0 = never);
                               #   a speed setting only: results do not depend on it

[solver]
type = "pbmpm"                 # pbmpm | mls (explicit MLS-MPM)
iterations = 6                 # pbmpm: constraint iterations per step

[output]                       # used by mpm_run
end_time = 2.0                 # s
metrics_interval = 0.005       # s between rows of metrics.csv; 0 = every step
snapshot_interval = 0.0        # s between PLY snapshots; 0 = none

[[materials]]                  # one table per material, referenced by name
name = "rubber"
model = "elastic"              # water | snow | elastic | fixed_corotated | neo_hookean
density = 1000                 # kg/m^3
youngs_modulus = 1e5           # Pa: snow, fixed_corotated, neo_hookean
poisson_ratio = 0.3            # snow, fixed_corotated, neo_hookean (2D: plane strain)
bulk_modulus = 1e5             # Pa: water under mls
crit_compression = 0.025       # snow: yield limits on the singular values of F
crit_stretch = 0.025           # snow
hardening = 10.0               # snow
relaxation = 1.0               # pbmpm: constraint relaxation (all models)
elasticity_ratio = 0.9         # pbmpm elastic: shape (1) vs volume (0) preservation
viscosity = 0.0                # pbmpm water
max_relaxation = 1.0           # pbmpm snow: cap on relaxation * hardening

[walls]                        # optional boxes lining the domain boundary
thickness = 0.0625
friction = 0.3

[[colliders]]
shape = "sphere"               # sphere | box
center = [1.0, 0.5, 0.5]
radius = 0.1                   # sphere
half_extents = [0.5, 0.05, 0.4]  # box
rotation = [0.0, 0.0, -25.0]   # box, degrees: Euler angles, R = Rz * Ry * Rx (2D: one angle)
friction = 0.2
sticky = false                 # true: a clamp. Grid nodes inside are held still and particles
                               #   inside are not pushed out (cantilevers, clamped bars)

[[bodies]]                     # particles placed at the start
shape = "ball"                 # ball | box
material = "rubber"
center = [0.5, 0.6, 0.5]
radius = 0.15                  # ball
half_extents = [0.1, 0.1, 0.1] # box
velocity = [1.5, 0.0, 0.0]
angular_velocity = [0.0, 0.0, 0.0]  # rad/s about `center` (2D: one number, counter-clockwise)
particles_per_cell = 2         # along each axis
jitter = 0.35                  # random offset, fraction of the particle spacing
seed = 1
enabled = true

[[emitters]]                   # continuous stream through a disk (3D) or segment (2D)
material = "rubber"
origin = [0.1, 0.8, 0.5]
direction = [1.0, 0.0, 0.0]
speed = 2.0                    # m/s
radius = 0.05
particles_per_cell = 2
jitter = 0.1
seed = 1
enabled = true

[[probes]]                     # mpm_run records the mean position of these particles
name = "tip"                   #   as metrics.csv columns probe_tip_x, _y, _z
center = [0.88, 0.4, 0.125]    # particles within `radius` of `center` at the start
radius = 0.03
```
