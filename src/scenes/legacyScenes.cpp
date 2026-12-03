#include "scenes/legacyScenes.h"

#include <cmath>

#include "core/sampling.h"

namespace mpm::scenes {

std::unique_ptr<Simulation> makeLegacyScene(const LegacySceneOptions& options)
{
    const bool is2D = options.dim == 2;

    SimParams params;
    params.dim = options.dim;
    if (is2D) {
        params.cells[0] = 100;
        params.cells[1] = 50;
        params.cells[2] = 0;
        params.solverIterations = 4;
        params.maxParticles = 30000;
    } else {
        params.cells[0] = 50;
        params.cells[1] = 25;
        params.cells[2] = 25;
        params.solverIterations = 6;
        params.maxParticles = 300000;
    }
    // Legacy gravity was g * cellsY in cell units: a 1 m tall domain.
    const float dx = 1.0f / static_cast<float>(params.cells[1]);
    params.dx = dx;
    params.dt = 1e-3f;

    auto sim = Simulation::create(params);

    // Legacy defaults: 2D used relaxation 0.9 and capped snow at 1, 3D used 1.5 and 2.
    MaterialParams base;
    base.density = 1000.0f;
    base.relaxation = is2D ? 0.9f : 1.5f;
    base.maxRelaxation = is2D ? 1.0f : 2.0f;
    for (MaterialModel model : {MaterialModel::Water, MaterialModel::Snow, MaterialModel::Elastic}) {
        MaterialParams m = base;
        m.model = model;
        sim->addMaterial(m);
    }

    // Domain walls, 2 cells thick.
    const float wall = 2.0f * dx;
    const float wallFriction = 0.2f;
    Float3 size{params.cells[0] * dx, params.cells[1] * dx, is2D ? 0.0f : params.cells[2] * dx};
    for (int axis = 0; axis < options.dim; ++axis) {
        for (int side = 0; side < 2; ++side) {
            ColliderDesc w;
            w.shape = ColliderDesc::Shape::Box;
            w.friction = wallFriction;
            w.isBoundary = true;
            for (int a = 0; a < options.dim; ++a) {
                w.center[a] = 0.5f * size[a];
                w.halfExtents[a] = 0.5f * size[a];
            }
            w.center[axis] = side == 0 ? 0.5f * wall : size[axis] - 0.5f * wall;
            w.halfExtents[axis] = 0.5f * wall;
            sim->addCollider(w);
        }
    }
    if (is2D) {
        for (auto [cx, cy, r] : {std::array<float, 3>{20, 35, 4}, std::array<float, 3>{80, 15, 8}}) {
            ColliderDesc s;
            s.shape = ColliderDesc::Shape::Sphere;
            s.center = {cx * dx, cy * dx, 0.0f};
            s.radius = r * dx;
            s.friction = 0.3f;
            sim->addCollider(s);
        }
    }

    // Two particles per cell along each axis.
    const float spacing = 0.5f * dx;
    const float volume = std::pow(spacing, static_cast<float>(options.dim));

    if (options.initialBall) {
        ParticleBatch ball;
        ball.material = options.material;
        ball.volume = volume;
        Float3 center{0.5f * size[0], 0.5f * size[1], 0.5f * size[2]};
        ball.positions = sampleBall(options.dim, center, (is2D ? 20.0f : 10.0f) * dx, spacing, 0.35f, 1337);
        sim->addParticles(ball);
    }

    EmitterDesc e;
    e.origin = {1.5f * dx, size[1] - (is2D ? 5.0f : 4.0f) * dx, 0.5f * size[2]};
    e.direction = {1.0f, 0.0f, 0.0f};
    e.speed = 100.0f * dx;
    e.radius = 2.0f * dx;
    e.spacing = spacing;
    e.jitter = 0.1f;
    e.material = options.material;
    e.seed = 4242;
    e.enabled = options.emitter;
    sim->addEmitter(e);

    return sim;
}

} // namespace mpm::scenes
