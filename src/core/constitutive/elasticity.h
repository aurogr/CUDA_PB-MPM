#pragma once

// Per-material dispatch of the energy-based models. Force-based solvers take their stress
// from here, and the metrics take their energy from here, so the reported elastic energy is
// always the potential of the forces that were applied.
//
// PB-MPM's `elastic` model is a constraint target with no energy; it is handled by the
// PB-MPM solver alone (solvers/pbmpm/constraints.h).

#include "core/constitutive/hyperelastic.h"
#include "core/constitutive/plasticity.h"

namespace mpm {

// Whether the model defines an energy density (and so forces) in the material table.
MPM_HD bool hasElasticEnergy(MaterialModel model) { return model != MaterialModel::Elastic; }

// Elastic energy density (J/m^3 of rest volume) of one particle.
template <int D>
MPM_HD float elasticEnergyDensity(const MaterialParams& mat, const Mat<D>& F, const Mat<D>& Fp, float J)
{
    switch (mat.model) {
    case MaterialModel::Water: return fluidEnergy(J, mat.bulkModulus);
    case MaterialModel::Snow: {
        const Lame l0 = lameParameters(mat);
        const float h = snowHardening(mat, Fp);
        return fixedCorotatedEnergy(F, Lame{l0.mu * h, l0.lambda * h});
    }
    case MaterialModel::FixedCorotated: return fixedCorotatedEnergy(F, lameParameters(mat));
    case MaterialModel::NeoHookean: return neoHookeanEnergy(F, lameParameters(mat));
    case MaterialModel::Elastic: break;
    }
    return 0.0f;
}

// Kirchhoff stress tau = P F^T (Pa).
template <int D>
MPM_HD Mat<D> kirchhoffStress(const MaterialParams& mat, const Mat<D>& F, const Mat<D>& Fp, float J)
{
    switch (mat.model) {
    case MaterialModel::Water: return fluidKirchhoff<D>(J, mat.bulkModulus);
    case MaterialModel::Snow: {
        const Lame l0 = lameParameters(mat);
        const float h = snowHardening(mat, Fp);
        return fixedCorotatedKirchhoff(F, Lame{l0.mu * h, l0.lambda * h});
    }
    case MaterialModel::FixedCorotated: return fixedCorotatedKirchhoff(F, lameParameters(mat));
    case MaterialModel::NeoHookean: return neoHookeanKirchhoff(F, lameParameters(mat));
    case MaterialModel::Elastic: break;
    }
    return Mat<D>();
}

// Advances the deformation state by the step's velocity-gradient increment L = dt * grad(v)
// and applies plasticity. Shared by the force-based solvers.
template <int D>
MPM_HD void advanceMaterialState(const MaterialParams& mat, const Mat<D>& L, Mat<D>& F, Mat<D>& Fp, float& J)
{
    switch (mat.model) {
    case MaterialModel::Water: advanceVolumeRatio(J, L); break;
    case MaterialModel::Snow: snowReturnMapping(mat, advanceDeformation(F, L), F, Fp); break;
    case MaterialModel::FixedCorotated:
    case MaterialModel::NeoHookean:
    case MaterialModel::Elastic: F = advanceDeformation(F, L); break;
    }
}

} // namespace mpm
