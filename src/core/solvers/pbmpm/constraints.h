#pragma once

// PB-MPM material constraints (Lewin et al., "A Position-Based Material Point Method",
// SIGGRAPH 2024), for both dimensions. Each projection moves the particle's displacement
// gradient Dp for the current step (dimensionless) towards a target that satisfies the
// material's constraint; F, Fp, J are the deformation state at the start of the step.
//
// State updates after the step and plasticity are shared with the force-based solvers
// (core/constitutive/); only the projections and PB-MPM's own stabilisation live here.
// Future XPBD continuum constraints (constraint functions of F with compliance and
// Lagrange multipliers) belong next to these, see docs/SOLVERS.md.

#include "core/constitutive/kinematics.h"
#include "core/constitutive/plasticity.h"
#include "core/math.h"
#include "core/params.h"

namespace mpm::pbmpm {

// --- Water: incompressibility on the volume ratio J, optional viscosity. ---

template <int D>
MPM_HD void projectWater(const MaterialParams& mat, float J, Mat<D>& Dp)
{
    // Viscosity: remove part of the deviatoric displacement.
    Mat<D> deviatoric = -1.0f * (Dp + Dp.transpose());
    Dp += mat.viscosity * 0.5f * deviatoric;

    // Volume preservation: det(I + D) * J = 1, with det(I + D) linearised as 1 + tr(D).
    // Adding alpha * I raises the trace by D * alpha.
    float alpha = (1.0f / D) * (1.0f / J - Dp.trace() - 1.0f);
    Dp += mat.relaxation * alpha * Mat<D>::identity();
}

// --- Snow: corotated target, relaxation scaled by Stomakhin hardening. ---

template <int D>
MPM_HD void projectSnow(const MaterialParams& mat, const Mat<D>& Fp, const Mat<D>& F, Mat<D>& Dp)
{
    Mat<D> fTrial = advanceDeformation(F, Dp);
    Mat<D> u, v;
    Vec<D> sigma;
    svd(fTrial, u, sigma, v);
    Mat<D> rotation = u * v.transpose();

    Mat<D> target = rotation * F.inverse() - Mat<D>::identity();
    float relaxation = fminf(mat.relaxation * snowHardening(mat, Fp), mat.maxRelaxation);
    Dp += (target - Dp) * relaxation;
}

// --- Elastic: blend of shape-preserving (rotation) and volume-preserving targets. ---

template <int D>
MPM_HD void projectElastic(const MaterialParams& mat, const Mat<D>& F, Mat<D>& Dp)
{
    Mat<D> fTrial = advanceDeformation(F, Dp);
    Mat<D> u, v;
    Vec<D> sigma;
    svd(fTrial, u, sigma, v);
    Mat<D> shape = u * v.transpose();

    // F / det(F)^(1/D) has unit determinant.
    float det = fTrial.det();
    float sign = det < 0.0f ? -1.0f : 1.0f;
    float clamped = fminf(fmaxf(fabsf(det), 0.1f), 1000.0f);
    Mat<D> volume = (1.0f / (sign * rootD<D>(clamped))) * fTrial;

    Mat<D> a = mat.elasticityRatio * shape + (1.0f - mat.elasticityRatio) * volume;
    Mat<D> target = a * F.inverse() - Mat<D>::identity();
    Dp += mat.relaxation * (target - Dp);
}

// --- Dispatch ---

template <int D>
MPM_HD void project(const MaterialParams& mat, const Mat<D>& F, const Mat<D>& Fp, float J, Mat<D>& Dp)
{
    switch (mat.model) {
    case MaterialModel::Water: projectWater(mat, J, Dp); break;
    case MaterialModel::Snow: projectSnow(mat, Fp, F, Dp); break;
    case MaterialModel::Elastic: projectElastic(mat, F, Dp); break;
    default: break; // not supported by PB-MPM (rejected when the material is added)
    }
}

// Advances the deformation state with the converged displacement gradient.
template <int D>
MPM_HD void advanceState(const MaterialParams& mat, const Mat<D>& Dp, Mat<D>& F, Mat<D>& Fp, float& J)
{
    switch (mat.model) {
    case MaterialModel::Water: advanceVolumeRatio(J, Dp); break;
    case MaterialModel::Snow: snowReturnMapping(mat, advanceDeformation(F, Dp), F, Fp); break;
    case MaterialModel::Elastic: {
        // PB-MPM stabilisation: keep the singular values of F in [0.2, 1000].
        Mat<D> u, v;
        Vec<D> sigma;
        svd(advanceDeformation(F, Dp), u, sigma, v);
        for (int i = 0; i < D; ++i) sigma[i] = fminf(fmaxf(sigma[i], 0.2f), 1000.0f);
        F = u.mulDiag(sigma) * v.transpose();
        break;
    }
    default: break;
    }
}

} // namespace mpm::pbmpm
