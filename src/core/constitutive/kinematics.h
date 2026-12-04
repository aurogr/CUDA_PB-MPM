#pragma once

// Deformation updates shared by every solver family. A solver supplies the particle's
// velocity-gradient increment for the step, L = dt * grad(v) (force-based solvers: dt * C;
// position-based solvers: the displacement gradient D), and these functions advance the
// deformation state with it.

#include "core/math.h"

namespace mpm {

// x^(1/D): square root in 2D, cube root in 3D.
template <int D>
MPM_HD float rootD(float x)
{
    if constexpr (D == 2)
        return sqrtf(x);
    else
        return cbrtf(x);
}

// F_new = (I + L) * F.
template <int D>
MPM_HD Mat<D> advanceDeformation(const Mat<D>& F, const Mat<D>& L)
{
    return (Mat<D>::identity() + L) * F;
}

// Volume ratio of a fluid tracked as a scalar: J_new = J * det(I + L), linearised as
// 1 + tr(L), and kept above 0.1 so a fluid particle never collapses.
template <int D>
MPM_HD void advanceVolumeRatio(float& J, const Mat<D>& L)
{
    J *= 1.0f + L.trace();
    J = fmaxf(J, 0.1f);
}

} // namespace mpm
