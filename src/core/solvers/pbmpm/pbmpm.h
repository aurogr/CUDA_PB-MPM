#pragma once

#include "core/solvers/gridTransfer.h"
#include "core/solvers/solver.h"

namespace mpm {

// Position-based MPM (Lewin et al. 2024). Works on the displacement form of the particle
// state (delta = v * dt, D = C * dt) for the duration of one step and converts back to
// velocities at the end, so the canonical state stays solver-independent.
//
// Per step: for each iteration, project the material constraints on D (Material), then
// round-trip the displacement field through the grid (P2G, Grid, G2P); finally advance
// positions and deformation (Integrate).
template <int D>
class PbmpmSolver final : public Solver<D> {
public:
    explicit PbmpmSolver(const SimParams& params);
    void step(Particles<D>& particles, const MaterialTable& materials, ColliderSet<D> colliders,
              const SimParams& params) override;

private:
    GridTransfer<D> transfer_;
    DeviceBuffer<Vec<D>> delta_; // particle displacement for this step (m)
    DeviceBuffer<Mat<D>> dgrad_; // particle displacement gradient for this step
};

extern template class PbmpmSolver<2>;
extern template class PbmpmSolver<3>;

} // namespace mpm
