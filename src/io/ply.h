#pragma once

#include <string>
#include <vector>

#include "core/simulation.h"

namespace mpm::io {

// Writes particles as a binary little-endian PLY point cloud with float x y z, vx vy vz,
// J and int material per vertex (readable by ParaView, Houdini, Blender, numpy, ...).
// In 2D, z and vz are zero.
void writePly(const std::string& path, const ParticleSnapshot& snapshot, const std::vector<float>& volumeRatio);

} // namespace mpm::io
