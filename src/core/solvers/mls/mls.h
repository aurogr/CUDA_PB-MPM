#pragma once

#include "core/solvers/gridTransfer.h"
#include "core/solvers/solver.h"

namespace mpm {

// Explicit MLS-MPM (Hu et al. 2018) with APIC transfers and symplectic Euler.
//
// Per step: evaluate each particle's Kirchhoff stress and fold it into the affine matrix
// that P2G scatters (Material); scatter momentum (P2G); add gravity and apply colliders on
// the grid (Grid); gather v and C (G2P); advance positions, F and plasticity (Integrate).
// Stable for dt below roughly 0.3 * dx / (elastic wave speed).
template <int D>
class MlsSolver final : public Solver<D> {
public:
    explicit MlsSolver(const SimParams& params);
    void step(Particles<D>& particles, const MaterialTable& materials, ColliderSet<D> colliders,
              const SimParams& params) override;

private:
    GridTransfer<D> transfer_;
    DeviceBuffer<Mat<D>> affine_; // C - dt * V0 * D^-1 * tau / m, scattered by P2G (1/s)
};

extern template class MlsSolver<2>;
extern template class MlsSolver<3>;

} // namespace mpm
