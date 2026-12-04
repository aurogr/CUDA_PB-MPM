#pragma once

// Public, dimension-agnostic interface to a simulation. Simulation::create() picks the
// 2D or 3D implementation from SimParams::dim. Host-side positions and vectors are passed
// as 3 floats; the third component is ignored in 2D.
//
// This header has no CUDA or graphics dependencies.

#include <array>
#include <cstdint>
#include <memory>
#include <random>
#include <vector>

#include "core/params.h"

namespace mpm {

using Float3 = std::array<float, 3>;

struct ColliderDesc {
    enum class Shape { Sphere, Box };
    Shape shape = Shape::Box;
    Float3 center{};
    Float3 halfExtents{}; // box half sizes; spheres use radius
    float radius = 0.0f;
    // Box orientation as Euler angles in radians, R = Rz * Ry * Rx. 2D uses only z.
    Float3 rotation{};
    float friction = 0.2f;
    // Domain walls; viewers may skip drawing them.
    bool isBoundary = false;
};

struct ParticleBatch {
    std::vector<Float3> positions;
    Float3 velocity{};
    int material = 0;
    float volume = 0.0f; // initial volume per particle (m^3, or m^2 in 2D)
};

// Continuous stream of particles through a disk (3D) or segment (2D) of the given radius,
// perpendicular to the direction. Emission is tied to simulated time, not wall time.
struct EmitterDesc {
    Float3 origin{};
    Float3 direction{1.0f, 0.0f, 0.0f};
    float speed = 1.0f;     // m/s
    float radius = 0.1f;    // m
    float spacing = 0.01f;  // m, distance between emitted particles
    float jitter = 0.05f;   // fraction of spacing
    int material = 0;
    uint32_t seed = 1;
    bool enabled = true;
};

// RGBA colours (0xAABBGGRR, i.e. bytes R,G,B,A in memory) per material, for render export.
using MaterialPalette = std::array<uint32_t, kMaxMaterials>;

// Host copy of the particle state. Matrices are row-major 3x3; in 2D only the upper-left
// 2x2 block is used and the rest is zero.
struct ParticleSnapshot {
    std::vector<Float3> x;
    std::vector<Float3> v;
    std::vector<std::array<float, 9>> F;
    std::vector<std::array<float, 9>> Fp; // plastic deformation gradient (identity unless snow)
    std::vector<float> J;
    std::vector<float> mass;
    std::vector<int32_t> material;
};

enum class SnapshotFields { Kinematics, All };

// Per-particle scalar that writeRenderData stores next to each position, for colour maps.
enum class RenderScalar {
    Speed,       // |v| (m/s)
    VolumeRatio, // J for water, det F otherwise (as in the metrics)
};

// GPU time per solver phase (ms), summed over the steps since the last reset. `material` is
// the constraint projection of position-based solvers or the stress evaluation of
// force-based ones.
struct PhaseTimings {
    double material = 0.0;
    double p2g = 0.0;
    double grid = 0.0;
    double g2p = 0.0;
    double integrate = 0.0;
    int64_t steps = 0;
    double total() const { return material + p2g + grid + g2p + integrate; }
};

class Simulation {
public:
    static std::unique_ptr<Simulation> create(const SimParams& params);
    virtual ~Simulation() = default;

    Simulation(const Simulation&) = delete;
    Simulation& operator=(const Simulation&) = delete;

    int dimension() const { return params_.dim; }
    const SimParams& params() const { return params_; }

    void setDt(float dt) { params_.dt = dt; }
    void setSolverIterations(int iterations) { params_.solverIterations = iterations; }
    // Per-phase GPU timing (see timings()); costs a synchronisation per step.
    void setProfiling(bool enabled) { params_.profile = enabled; }

    // Throws std::invalid_argument if the solver does not implement the material's model.
    int addMaterial(const MaterialParams& material);
    int materialCount() const { return materials_.count; }
    MaterialParams& material(int index) { return materials_.entries[index]; }
    const MaterialParams& material(int index) const { return materials_.entries[index]; }

    virtual void addCollider(const ColliderDesc& collider) = 0;
    const std::vector<ColliderDesc>& colliders() const { return colliders_; }

    // Appends particles; returns how many were added (fewer if capacity is reached).
    virtual int addParticles(const ParticleBatch& batch) = 0;
    virtual int particleCount() const = 0;
    int particleCapacity() const { return params_.maxParticles; }

    int addEmitter(const EmitterDesc& emitter);
    EmitterDesc& emitter(int index) { return emitters_[index].desc; }
    int emitterCount() const { return static_cast<int>(emitters_.size()); }

    // Advances the simulation by one time step of params().dt.
    void step();
    double time() const { return time_; }
    int64_t stepCount() const { return steps_; }

    // Copies particle state to the host. Kinematics fills x, v, mass and material only.
    virtual void download(ParticleSnapshot& out, SnapshotFields fields = SnapshotFields::All) const = 0;

    // Blocks until all queued GPU work has finished (for wall-clock timing).
    virtual void synchronize() const = 0;

    // Per-phase GPU timings, collected when SimParams::profile is set.
    virtual PhaseTimings timings() const = 0;
    virtual void resetTimings() = 0;

    // Writes one xyz1 float4 position and one RGBA colour per particle into device
    // buffers (e.g. mapped graphics buffers). Returns the particle count written.
    virtual int writeRenderPoints(float* deviceXyzw, uint32_t* deviceRgba, const MaterialPalette& palette) const = 0;

    // Writes one (x, y, z, scalar) float4 and the material index per particle into device
    // buffers, for viewers that colour particles in their shaders. Enqueued on the default
    // stream; returns the particle count written.
    virtual int writeRenderData(float* deviceXyzs, int32_t* deviceMaterial, RenderScalar scalar) const = 0;

protected:
    explicit Simulation(const SimParams& params);
    virtual void advance() = 0;

    SimParams params_;
    MaterialTable materials_;
    std::vector<ColliderDesc> colliders_;

private:
    struct EmitterState {
        EmitterDesc desc;
        float travelled = 0.0f;
        std::mt19937 rng;
    };
    void runEmitters();

    std::vector<EmitterState> emitters_;
    double time_ = 0.0;
    int64_t steps_ = 0;
};

} // namespace mpm
