#pragma once

#include "core/math.h"

namespace mpm {

// Number of grid nodes in the quadratic B-spline stencil: 3 per axis.
template <int D>
inline constexpr int kStencilSize = D == 2 ? 9 : 27;

// Quadratic B-spline weights for a particle at xg, given in grid units (position / dx).
// Fills the per-axis weights w[k][axis] and their derivatives dw[k][axis] (in grid units)
// for the 3 stencil nodes base + k, and returns the base node.
template <int D>
struct QuadraticWeights {
    int base[D];
    Vec<D> w[3];
    Vec<D> dw[3];

    MPM_HD explicit QuadraticWeights(const Vec<D>& xg)
    {
        for (int i = 0; i < D; ++i) {
            float b = floorf(xg[i] - 0.5f);
            base[i] = static_cast<int>(b);
            float fx = xg[i] - b; // in [0.5, 1.5)
            float d0 = 1.5f - fx;
            float d1 = fx - 1.0f;
            float d2 = fx - 0.5f;
            w[0][i] = 0.5f * d0 * d0;
            w[1][i] = 0.75f - d1 * d1;
            w[2][i] = 0.5f * d2 * d2;
            dw[0][i] = fx - 1.5f;
            dw[1][i] = -2.0f * (fx - 1.0f);
            dw[2][i] = fx - 0.5f;
        }
    }

    // Offset (0..2 per axis) of stencil entry k, x fastest.
    MPM_HD static void offset(int k, int o[D])
    {
        for (int i = 0; i < D; ++i) {
            o[i] = k % 3;
            k /= 3;
        }
    }

    MPM_HD float weight(const int o[D]) const
    {
        float r = 1.0f;
        for (int i = 0; i < D; ++i) r *= w[o[i]][i];
        return r;
    }
};

} // namespace mpm
