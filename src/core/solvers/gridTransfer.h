#pragma once

// The particle-grid round trip that every MPM solver shares: scatter an affine field to the
// grid, turn node sums into node values and apply colliders, gather the field back.
//
// The field is generic. Each particle carries a vector a_p and an affine matrix A_p, and
// the transfer is
//   scatter:  m_i u_i = sum_p w_ip m_p (a_p + A_p (x_i - x_p))
//   nodes:    u_i <- m_i u_i / m_i + increment, then collider projection
//   gather:   a_p = sum_i w_ip u_i,   A_p = 4 / dx^2 sum_i w_ip u_i (x_i - x_p)^T
// MLS-MPM transfers velocity (a = v, A = C plus its stress term); PB-MPM transfers the
// displacement of the step (a = delta, A = displacement gradient). The quadratic B-spline
// kernel gives the APIC inertia tensor D_p^-1 = 4 / dx^2.
//
// In deterministic mode the scatter accumulates in 64-bit fixed point, so sums do not
// depend on the order of the atomic additions.

#include "core/colliders.h"
#include "core/deviceBuffer.h"
#include "core/params.h"
#include "core/state.h"

namespace mpm {

template <int D>
class GridTransfer {
public:
    // valueUnit is a typical magnitude of the transferred field (m for displacements, m/s
    // for velocities); it sets the fixed-point resolution in deterministic mode.
    void initialize(const SimParams& params, float valueUnit);

    // Clears the grid and scatters the particles' (a, A) field.
    void scatter(const ParticleView<D>& particles, const Vec<D>* a, const Mat<D>* A);
    // Node values u = sum / mass + increment; nodes below the mass threshold get u = 0.
    // Colliders test the node at x_i + lookahead * u.
    void updateNodes(ColliderSet<D> colliders, Vec<D> increment, float lookahead);
    // Gathers the node values back into (a, A).
    void gather(const ParticleView<D>& particles, Vec<D>* a, Mat<D>* A);

private:
    Grid<D> grid_;
    // Fixed-point accumulators for deterministic mode: mass, then D field components.
    DeviceBuffer<long long> fixed_;
    float massThreshold_ = 0.0f;
    float massScale_ = 0.0f;  // fixed-point units per kg
    float valueScale_ = 0.0f; // fixed-point units per kg * valueUnit
};

extern template class GridTransfer<2>;
extern template class GridTransfer<3>;

} // namespace mpm
