#pragma once

// Scene files: a TOML description of a simulation (domain, solver, materials, colliders,
// bodies, emitters, outputs). See scenes/README.md for the format.

#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "core/simulation.h"

namespace mpm::scene {

class SceneError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

struct MaterialSpec {
    std::string name;
    MaterialParams params;
};

struct BodySpec {
    enum class Shape { Ball, Box };
    Shape shape = Shape::Ball;
    std::string material;
    Float3 center{};
    float radius = 0.0f;  // ball
    Float3 halfExtents{}; // box
    Float3 velocity{};
    Float3 angularVelocity{}; // rad/s about the body's center; 2D uses the z component
    float particlesPerCell = 2.0f; // along each axis
    float jitter = 0.35f;          // fraction of the particle spacing
    uint32_t seed = 1;
    bool enabled = true;
};

struct EmitterSpec {
    std::string material;
    Float3 origin{};
    Float3 direction{1.0f, 0.0f, 0.0f};
    float speed = 1.0f;
    float radius = 0.1f;
    float particlesPerCell = 2.0f;
    float jitter = 0.1f;
    uint32_t seed = 1;
    bool enabled = true;
};

// Boxes lining the domain boundary, `thickness` thick.
struct WallsSpec {
    bool enabled = false;
    float thickness = 0.0f;
    float friction = 0.2f;
};

// A set of particles tracked through the run: those within `radius` of `center` at the
// start. mpm_run records their mean position (e.g. the tip of a cantilever).
struct ProbeSpec {
    std::string name;
    Float3 center{};
    float radius = 0.0f;
};

struct OutputSpec {
    double endTime = 1.0;              // s
    double metricsInterval = 1.0 / 60; // s; 0 writes metrics every step
    double snapshotInterval = 0.0;     // s; 0 disables particle snapshots
};

struct SceneDesc {
    std::string name;
    std::string description;
    SimParams sim; // includes the solver type; dt is the effective step (see explicitCfl)
    // simulation.explicit_cfl: for explicit solvers, dt = min(dt, explicitCfl * dx / c) with c
    // the fastest elastic wave speed. 0 leaves dt as given.
    float explicitCfl = 0.0f;
    std::vector<MaterialSpec> materials;
    WallsSpec walls;
    std::vector<ColliderDesc> colliders;
    std::vector<BodySpec> bodies;
    std::vector<EmitterSpec> emitters;
    std::vector<ProbeSpec> probes;
    OutputSpec output;

    // Problems that do not stop the scene from running (e.g. a time step above the
    // stability limit of an explicit solver).
    std::vector<std::string> warnings;

    // The scene as TOML after overrides were applied.
    std::string resolvedToml;

    // Index of the named material; throws SceneError if there is none.
    int materialIndex(const std::string& materialName) const;
};

// Parses a scene. Each override has the form "path.to.key=value", where the value is a
// TOML value (bare words are taken as strings). Path segments index arrays of tables by
// position ("bodies.0.radius") or by their name key ("materials.water.density").
SceneDesc parseScene(std::string_view toml, const std::vector<std::string>& overrides = {},
                     std::string_view sourceName = "scene");

SceneDesc loadScene(const std::filesystem::path& path, const std::vector<std::string>& overrides = {});

// Creates the simulation and adds the scene's materials, colliders, bodies and emitters.
std::unique_ptr<Simulation> buildSimulation(const SceneDesc& scene);

// Indices of the particles inside the probe's sphere in `snapshot` (call at the start).
std::vector<int> probeParticles(const ProbeSpec& probe, const ParticleSnapshot& snapshot, int dim);

} // namespace mpm::scene
