# Scene files

A scene is a TOML file describing one simulation. Run it headless with `mpm_run` or
interactively with `legacy_viewer`:

```
mpm_run scenes/elastic_drop_3d.toml --set solver.iterations=12 -o runs/drop_it12
legacy_viewer scenes/elastic_drop_3d.toml
```

All values are SI units (m, s, kg, Pa); angles are in degrees. Vectors have one component
per dimension. Unknown keys are errors, so a typo never goes unnoticed.

| Scene | What it shows |
|---|---|
| `legacy_2d.toml`, `legacy_3d.toml` | The scenes the legacy 2D and 3D apps hard-coded (regression reference). |
| `elastic_drop_2d.toml`, `elastic_drop_3d.toml` | An elastic ball thrown onto the floor: bounces, energy loss at contact. |
| `elastic_ramp_3d.toml` | An elastic block sliding down a ramp tilted 25° (rotated collider, friction). |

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
dx = 0.03125                   # cell size (m)
dt = 0.001                     # time step (s)
gravity = [0.0, -9.81, 0.0]    # default
max_particles = 300000         # particle capacity, including emitted particles
grid_mass_threshold = 0.0      # kg; 0 = 1e-5 of a cell full of water
deterministic = false          # bitwise reproducible runs (fixed-point P2G, ~10% slower)

[solver]
type = "pbmpm"                 # the only solver so far
iterations = 6

[output]                       # used by mpm_run
end_time = 2.0                 # s
metrics_interval = 0.005       # s between rows of metrics.csv; 0 = every step
snapshot_interval = 0.0        # s between PLY snapshots; 0 = none

[[materials]]                  # one table per material, referenced by name
name = "rubber"
model = "elastic"              # water | snow | elastic
density = 1000                 # kg/m^3
relaxation = 1.0               # PB-MPM constraint relaxation (all models)
elasticity_ratio = 0.9         # elastic: shape (1) vs volume (0) preservation
viscosity = 0.0                # water
crit_compression = 0.025       # snow
crit_stretch = 0.025           # snow
hardening = 10.0               # snow
max_relaxation = 1.0           # snow: cap on relaxation * hardening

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

[[bodies]]                     # particles placed at the start
shape = "ball"                 # ball | box
material = "rubber"
center = [0.5, 0.6, 0.5]
radius = 0.15                  # ball
half_extents = [0.1, 0.1, 0.1] # box
velocity = [1.5, 0.0, 0.0]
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
```
