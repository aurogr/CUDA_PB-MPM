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
    // Box rotation in radians: about z in 2D, about y in 3D.
    float rotation = 0.0f;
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

    // Copies particle state to the host (3 floats per particle).
    virtual void downloadPositions(std::vector<Float3>& out) const = 0;
    virtual void downloadVelocities(std::vector<Float3>& out) const = 0;

    // Writes one xyz1 float4 position and one RGBA colour per particle into device
    // buffers (e.g. mapped graphics buffers). Returns the particle count written.
    virtual int writeRenderPoints(float* deviceXyzw, uint32_t* deviceRgba, const MaterialPalette& palette) const = 0;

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
