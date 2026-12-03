#pragma once

#include <cstdint>
#include <vector>

#include "core/simulation.h"

namespace mpm {

// Particles on a regular lattice of the given spacing inside a disk (2D) or ball (3D),
// each displaced by a uniform random jitter of up to jitterFraction * spacing per axis.
std::vector<Float3> sampleBall(int dim, const Float3& center, float radius, float spacing, float jitterFraction,
                               uint32_t seed);

// Same lattice and jitter, inside an axis-aligned box given by its centre and half extents.
std::vector<Float3> sampleBox(int dim, const Float3& center, const Float3& halfExtents, float spacing,
                              float jitterFraction, uint32_t seed);

} // namespace mpm
