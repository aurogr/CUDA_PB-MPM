#pragma once

// PB-MPM material constraints (Lewin et al., "A Position-Based Material Point Method",
// SIGGRAPH 2024), written for both dimensions. D is the particle's displacement gradient
// for the current step (dimensionless); F, Fp, J are the deformation state at the start
// of the step.

#include "core/math.h"
#include "core/params.h"

namespace mpm::pbmpm {

// x^(1/D): square root in 2D, cube root in 3D.
template <int D>
MPM_HD float rootD(float x)
{
    if constexpr (D == 2)
        return sqrtf(x);
    else
        return cbrtf(x);
}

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

template <int D>
MPM_HD void updateWater(float& J, const Mat<D>& Dp)
{
    J *= 1.0f + Dp.trace();
    J = fmaxf(J, 0.1f);
}

// --- Snow: corotated elastic target with Stomakhin hardening and plastic yield. ---

template <int D>
MPM_HD void projectSnow(const MaterialParams& mat, const Mat<D>& Fp, const Mat<D>& F, Mat<D>& Dp)
{
    Mat<D> fTrial = (Mat<D>::identity() + Dp) * F;
    Mat<D> u, v;
    Vec<D> sigma;
    svd(fTrial, u, sigma, v);
    Mat<D> rotation = u * v.transpose();

    Mat<D> target = rotation * F.inverse() - Mat<D>::identity();
    float jp = fmaxf(Fp.det(), 0.01f);
    float hardening = expf(mat.hardening * (1.0f - jp));
    float relaxation = fminf(mat.relaxation * hardening, mat.maxRelaxation);
    Dp += (target - Dp) * relaxation;
}

template <int D>
MPM_HD void updateSnow(const MaterialParams& mat, Mat<D>& Fp, Mat<D>& F, const Mat<D>& Dp)
{
    Mat<D> fTrial = (Mat<D>::identity() + Dp) * F;
    Mat<D> u, v;
    Vec<D> sigma;
    svd(fTrial, u, sigma, v);

    // Yield: clamp the elastic singular values; the excess goes into Fp.
    Vec<D> elastic, plasticRatio;
    for (int i = 0; i < D; ++i) {
        elastic[i] = fminf(fmaxf(sigma[i], 1.0f - mat.critCompression), 1.0f + mat.critStretch);
        // |sigma|: an inverted trial state is un-inverted by the clamp above; the plastic
        // part keeps a positive determinant.
        plasticRatio[i] = fabsf(sigma[i]) / fmaxf(elastic[i], 1e-6f);
    }
    F = u.mulDiag(elastic) * v.transpose();

    Mat<D> fpNew = v.mulDiag(plasticRatio) * v.transpose() * Fp;
    float jpNew = fpNew.det();
    const float minJp = 0.2f;
    if (jpNew < minJp) fpNew *= rootD<D>(minJp / fmaxf(jpNew, 1e-6f));
    Fp = fpNew;
}

// --- Elastic: blend of shape-preserving (rotation) and volume-preserving targets. ---

template <int D>
MPM_HD void projectElastic(const MaterialParams& mat, const Mat<D>& F, Mat<D>& Dp)
{
    Mat<D> fTrial = (Mat<D>::identity() + Dp) * F;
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

template <int D>
MPM_HD void updateElastic(Mat<D>& F, const Mat<D>& Dp)
{
    Mat<D> fNew = (Mat<D>::identity() + Dp) * F;
    Mat<D> u, v;
    Vec<D> sigma;
    svd(fNew, u, sigma, v);
    for (int i = 0; i < D; ++i) sigma[i] = fminf(fmaxf(sigma[i], 0.2f), 1000.0f);
    F = u.mulDiag(sigma) * v.transpose();
}

} // namespace mpm::pbmpm
