#pragma once

#include "core/colliders.h"
#include "core/params.h"
#include "core/state.h"

namespace mpm {

// Position-based MPM solver. Works on the displacement form of the particle state
// (delta = v * dt, D = C * dt) for the duration of one step and converts back to
// velocities at the end, so the canonical state stays solver-independent.
template <int D>
class PbmpmSolver {
public:
    void initialize(const SimParams& params);
    void step(Particles<D>& particles, const MaterialTable& materials, ColliderSet<D> colliders, const SimParams& params);

private:
    Grid<D> grid_;
    DeviceBuffer<Vec<D>> delta_; // particle displacement for this step (m)
    DeviceBuffer<Mat<D>> dgrad_; // particle displacement gradient for this step
    float gridMassThreshold_ = 0.0f;
};

extern template class PbmpmSolver<2>;
extern template class PbmpmSolver<3>;

} // namespace mpm
