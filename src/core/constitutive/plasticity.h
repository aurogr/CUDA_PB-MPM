#pragma once

// Plastic flow, applied after the elastic deformation gradient has been advanced. These are
// independent of how the solver enforces elasticity (forces or constraints), so every
// solver family uses them.

#include "core/constitutive/kinematics.h"
#include "core/params.h"

namespace mpm {

// Snow (Stomakhin et al. 2013): stiffness multiplier exp(xi * (1 - Jp)). Force-based solvers
// scale the Lame parameters with it; PB-MPM scales the constraint relaxation.
template <int D>
MPM_HD float snowHardening(const MaterialParams& mat, const Mat<D>& Fp)
{
    const float jp = fmaxf(Fp.det(), 0.01f);
    return expf(mat.hardening * (1.0f - jp));
}

// Snow return mapping. fTrial is the advanced deformation gradient; its singular values are
// clamped to [1 - crit_compression, 1 + crit_stretch], the clamped part becomes the new
// elastic F and the excess moves into Fp (F * Fp is unchanged).
template <int D>
MPM_HD void snowReturnMapping(const MaterialParams& mat, const Mat<D>& fTrial, Mat<D>& F, Mat<D>& Fp)
{
    Mat<D> u, v;
    Vec<D> sigma;
    svd(fTrial, u, sigma, v);

    Vec<D> elastic, plasticRatio;
    for (int i = 0; i < D; ++i) {
        elastic[i] = fminf(fmaxf(sigma[i], 1.0f - mat.critCompression), 1.0f + mat.critStretch);
        // |sigma|: an inverted trial state is un-inverted by the clamp above; the plastic
        // part keeps a positive determinant.
        plasticRatio[i] = fabsf(sigma[i]) / fmaxf(elastic[i], 1e-6f);
    }
    F = u.mulDiag(elastic) * v.transpose();

    Mat<D> fpNew = v.mulDiag(plasticRatio) * v.transpose() * Fp;
    const float jpNew = fpNew.det();
    const float minJp = 0.2f;
    if (jpNew < minJp) fpNew *= rootD<D>(minJp / fmaxf(jpNew, 1e-6f));
    Fp = fpNew;
}

} // namespace mpm
