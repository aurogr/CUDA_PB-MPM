#pragma once

#include <memory>

#include "core/simulation.h"

namespace mpm::scenes {

// The scenes the legacy 2D (tag legacy-2d) and 3D (tag legacy-3d) apps hard-coded,
// expressed in SI units. The legacy code worked in cell units with gravity scaled by the
// grid height, which is the same as a 1 m tall domain: dx = 1 / cellsY.
struct LegacySceneOptions {
    int dim = 3;
    bool initialBall = true;
    bool emitter = false;
    // Material of the ball and the emitter: 0 water, 1 snow, 2 elastic.
    int material = 0;
};

// Material ids in the returned simulation match MaterialModel: 0 water, 1 snow, 2 elastic.
std::unique_ptr<Simulation> makeLegacyScene(const LegacySceneOptions& options);

} // namespace mpm::scenes
