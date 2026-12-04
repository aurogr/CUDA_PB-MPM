#pragma once

// Hyperelastic energy densities and their stresses, per unit rest volume. These are plain
// functions of F and the Lame parameters, with no knowledge of any solver:
//   - force-based solvers (MLS-MPM, implicit MPM) use the stresses;
//   - metrics use the energies;
//   - a constraint-based solver (XPBD) can express the same energy as constraints
//     C(F) with compliance, and use the energy here to check that equivalence.
//
// Notation: P = dPsi/dF (first Piola-Kirchhoff), tau = P F^T (Kirchhoff). MLS-MPM needs
// tau. 2D is plane strain: the same formulas with D = 2.

#include "core/math.h"
#include "core/params.h"

namespace mpm {

struct Lame {
    float mu;     // shear modulus (Pa)
    float lambda; // first Lame parameter (Pa)
};

MPM_HD Lame lameParameters(float youngsModulus, float poissonRatio)
{
    const float E = youngsModulus, nu = poissonRatio;
    return {E / (2.0f * (1.0f + nu)), E * nu / ((1.0f + nu) * (1.0f - 2.0f * nu))};
}

MPM_HD Lame lameParameters(const MaterialParams& mat)
{
    return lameParameters(mat.youngsModulus, mat.poissonRatio);
}

// Speed of the fastest elastic wave (P-wave) in m/s; explicit solvers need dt below about
// dx / speed.
MPM_HD float elasticWaveSpeed(const MaterialParams& mat)
{
    if (mat.model == MaterialModel::Water) return sqrtf(mat.bulkModulus / mat.density);
    const Lame l = lameParameters(mat);
    return sqrtf((l.lambda + 2.0f * l.mu) / mat.density);
}

// Cofactor matrix J * F^-T, defined (and smooth) for singular F.
template <int D>
MPM_HD Mat<D> cofactor(const Mat<D>& f)
{
    Mat<D> c;
    if constexpr (D == 2) {
        c(0, 0) = f(1, 1);
        c(0, 1) = -f(1, 0);
        c(1, 0) = -f(0, 1);
        c(1, 1) = f(0, 0);
    } else {
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) {
                const int i1 = (i + 1) % 3, i2 = (i + 2) % 3, j1 = (j + 1) % 3, j2 = (j + 2) % 3;
                c(i, j) = f(i1, j1) * f(i2, j2) - f(i1, j2) * f(i2, j1);
            }
    }
    return c;
}

// --- Fixed corotated (Stomakhin et al. 2012) ---
// Psi = mu * |F - R|^2 + lambda / 2 * (J - 1)^2, with R the rotation of the polar
// decomposition. Defined for inverted F.

template <int D>
MPM_HD float fixedCorotatedEnergy(const Mat<D>& F, Lame l)
{
    Mat<D> u, v;
    Vec<D> sigma;
    svd(F, u, sigma, v);
    float shear = 0.0f, J = 1.0f;
    for (int i = 0; i < D; ++i) {
        shear += (sigma[i] - 1.0f) * (sigma[i] - 1.0f);
        J *= sigma[i];
    }
    return l.mu * shear + 0.5f * l.lambda * (J - 1.0f) * (J - 1.0f);
}

template <int D>
MPM_HD Mat<D> fixedCorotatedPiola(const Mat<D>& F, Lame l)
{
    Mat<D> R, S;
    polar(F, R, S);
    const float J = F.det();
    return 2.0f * l.mu * (F - R) + l.lambda * (J - 1.0f) * cofactor(F);
}

template <int D>
MPM_HD Mat<D> fixedCorotatedKirchhoff(const Mat<D>& F, Lame l)
{
    Mat<D> R, S;
    polar(F, R, S);
    const float J = F.det();
    return 2.0f * l.mu * (F - R) * F.transpose() + (l.lambda * (J - 1.0f) * J) * Mat<D>::identity();
}

// --- Neo-Hookean (compressible, Bonet & Wood) ---
// Psi = mu / 2 * (tr(F^T F) - D) - mu * log J + lambda / 2 * (log J)^2.
// The energy is undefined for J <= 0; J is clamped to kNeoHookeanMinJ, which keeps the
// stress finite (and strongly repulsive) for collapsed or inverted particles.

inline constexpr float kNeoHookeanMinJ = 1e-3f;

template <int D>
MPM_HD float neoHookeanEnergy(const Mat<D>& F, Lame l)
{
    float trace = 0.0f;
    for (int i = 0; i < D; ++i)
        for (int j = 0; j < D; ++j) trace += F(i, j) * F(i, j);
    const float logJ = logf(fmaxf(F.det(), kNeoHookeanMinJ));
    return 0.5f * l.mu * (trace - D) - l.mu * logJ + 0.5f * l.lambda * logJ * logJ;
}

template <int D>
MPM_HD Mat<D> neoHookeanPiola(const Mat<D>& F, Lame l)
{
    const float J = fmaxf(F.det(), kNeoHookeanMinJ);
    const Mat<D> fInvT = cofactor(F) * (1.0f / J);
    return l.mu * (F - fInvT) + l.lambda * logf(J) * fInvT;
}

template <int D>
MPM_HD Mat<D> neoHookeanKirchhoff(const Mat<D>& F, Lame l)
{
    const float J = fmaxf(F.det(), kNeoHookeanMinJ);
    return l.mu * (F * F.transpose() - Mat<D>::identity()) + (l.lambda * logf(J)) * Mat<D>::identity();
}

// --- Weakly compressible fluid ---
// Psi(J) = K / 2 * (J - 1)^2 on the tracked volume ratio J; pressure only, no shear.

MPM_HD float fluidEnergy(float J, float bulkModulus) { return 0.5f * bulkModulus * (J - 1.0f) * (J - 1.0f); }

template <int D>
MPM_HD Mat<D> fluidKirchhoff(float J, float bulkModulus)
{
    return (bulkModulus * J * (J - 1.0f)) * Mat<D>::identity();
}

} // namespace mpm
