#pragma once

#include <cstdint>
#include <vector>

#include "core/simulation.h"

namespace mpm {

// Particles on a regular lattice of the given spacing inside a disk (2D) or ball (3D),
// each displaced by a uniform random jitter of up to jitterFraction * spacing per axis.
std::vector<Float3> sampleBall(int dim, const Float3& center, float radius, float spacing, float jitterFraction,
                               uint32_t seed);

} // namespace mpm
