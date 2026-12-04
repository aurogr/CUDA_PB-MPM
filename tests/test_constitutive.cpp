// Host-side tests for the constitutive building blocks shared by the solver families
// (core/constitutive/). They are __host__ __device__, so these results hold in the kernels.

#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <cmath>
#include <random>

#include "core/constitutive/elasticity.h"

using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;
using namespace mpm;

namespace {

template <int D>
float maxAbsDiff(const Mat<D>& a, const Mat<D>& b)
{
    float m = 0.0f;
    for (int i = 0; i < D; ++i)
        for (int j = 0; j < D; ++j) m = std::fmax(m, std::fabs(a(i, j) - b(i, j)));
    return m;
}

// I + scale * (uniform random in [-1, 1]), with det > 0.2.
template <int D>
Mat<D> randomDeformation(std::mt19937& rng, float scale)
{
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    while (true) {
        Mat<D> f = Mat<D>::identity();
        for (int i = 0; i < D; ++i)
            for (int j = 0; j < D; ++j) f(i, j) += scale * u(rng);
        if (f.det() > 0.2f) return f;
    }
}

template <int D>
Mat<D> randomRotation(std::mt19937& rng)
{
    Mat<D> r, s;
    polar(randomDeformation<D>(rng, 1.0f), r, s);
    return r;
}

// Central-difference gradient of an energy, in double steps around a float F.
template <int D, typename Energy>
Mat<D> numericGradient(const Mat<D>& f, Energy energy)
{
    const float h = 1e-3f;
    Mat<D> g;
    for (int i = 0; i < D; ++i)
        for (int j = 0; j < D; ++j) {
            Mat<D> plus = f, minus = f;
            plus(i, j) += h;
            minus(i, j) -= h;
            g(i, j) = static_cast<float>((double(energy(plus)) - double(energy(minus))) / (double(plus(i, j)) - minus(i, j)));
        }
    return g;
}

const Lame kLame{1.0f, 2.0f}; // unit-scale moduli keep float round-off comparable to the tolerances

} // namespace

TEST_CASE("Lame parameters from Young's modulus and Poisson's ratio", "[constitutive]")
{
    const Lame l = lameParameters(1e5f, 0.3f);
    CHECK_THAT(l.mu, WithinRel(1e5 / 2.6, 1e-6));
    CHECK_THAT(l.lambda, WithinRel(1e5 * 0.3 / (1.3 * 0.4), 1e-6));

    MaterialParams rubber;
    rubber.model = MaterialModel::NeoHookean;
    rubber.youngsModulus = 1e5f;
    rubber.poissonRatio = 0.3f;
    CHECK_THAT(elasticWaveSpeed(rubber), WithinRel(std::sqrt((l.lambda + 2 * l.mu) / 1000.0), 1e-6));
}

TEMPLATE_TEST_CASE_SIG("Stresses are the derivatives of the energies", "[constitutive]", ((int D), D), 2, 3)
{
    std::mt19937 rng(7 + D);
    for (int k = 0; k < 20; ++k) {
        const Mat<D> f = randomDeformation<D>(rng, 0.3f);
        INFO("sample " << k);

        const Mat<D> pFc = fixedCorotatedPiola(f, kLame);
        CHECK(maxAbsDiff(pFc, numericGradient<D>(f, [](const Mat<D>& x) { return fixedCorotatedEnergy(x, kLame); })) <
              5e-3f);
        CHECK(maxAbsDiff(fixedCorotatedKirchhoff(f, kLame), pFc * f.transpose()) < 1e-4f);

        const Mat<D> pNh = neoHookeanPiola(f, kLame);
        CHECK(maxAbsDiff(pNh, numericGradient<D>(f, [](const Mat<D>& x) { return neoHookeanEnergy(x, kLame); })) <
              5e-3f);
        CHECK(maxAbsDiff(neoHookeanKirchhoff(f, kLame), pNh * f.transpose()) < 1e-4f);
    }

    // Fluid: Psi(J) = K/2 (J - 1)^2, tau = J dPsi/dJ I.
    const float J = 0.9f, K = 3.0f;
    CHECK_THAT(fluidKirchhoff<D>(J, K)(0, 0), WithinAbs(J * K * (J - 1.0f), 1e-6));
    CHECK_THAT(fluidEnergy(J, K), WithinAbs(0.5 * K * 0.01, 1e-6));
}

TEMPLATE_TEST_CASE_SIG("Hyperelastic energies are rotation invariant and zero at rest", "[constitutive]", ((int D), D),
                       2, 3)
{
    std::mt19937 rng(11 + D);
    for (int k = 0; k < 10; ++k) {
        const Mat<D> r = randomRotation<D>(rng);
        const Mat<D> f = randomDeformation<D>(rng, 0.3f);
        INFO("sample " << k);
        // A pure rotation stores no energy and has no stress.
        CHECK_THAT(fixedCorotatedEnergy(r, kLame), WithinAbs(0.0, 1e-5));
        CHECK_THAT(neoHookeanEnergy(r, kLame), WithinAbs(0.0, 1e-5));
        CHECK(maxAbsDiff(fixedCorotatedKirchhoff(r, kLame), Mat<D>()) < 1e-5f);
        CHECK(maxAbsDiff(neoHookeanKirchhoff(r, kLame), Mat<D>()) < 1e-5f);
        // Rotating the deformed state does not change its energy.
        CHECK_THAT(fixedCorotatedEnergy(r * f, kLame), WithinAbs(fixedCorotatedEnergy(f, kLame), 1e-4));
        CHECK_THAT(neoHookeanEnergy(r * f, kLame), WithinAbs(neoHookeanEnergy(f, kLame), 1e-4));
    }
}

TEMPLATE_TEST_CASE_SIG("Snow return mapping keeps F * Fp and clamps the elastic part", "[constitutive]", ((int D), D),
                       2, 3)
{
    MaterialParams snow;
    snow.model = MaterialModel::Snow;
    snow.critCompression = 0.025f;
    snow.critStretch = 0.0075f;
    std::mt19937 rng(3 + D);
    for (int k = 0; k < 10; ++k) {
        const Mat<D> fTrial = randomDeformation<D>(rng, 0.1f);
        const Mat<D> fpOld = randomDeformation<D>(rng, 0.05f);
        Mat<D> f, fp = fpOld;
        snowReturnMapping(snow, fTrial, f, fp);
        INFO("sample " << k);
        CHECK(maxAbsDiff(f * fp, fTrial * fpOld) < 1e-4f);
        Mat<D> u, v;
        Vec<D> sigma;
        svd(f, u, sigma, v);
        for (int i = 0; i < D; ++i) {
            CHECK(sigma[i] >= 1.0f - snow.critCompression - 1e-5f);
            CHECK(sigma[i] <= 1.0f + snow.critStretch + 1e-5f);
        }
    }
}

TEST_CASE("Energy-based models are distinguished from PB-MPM's constraint blend", "[constitutive]")
{
    CHECK_FALSE(hasElasticEnergy(MaterialModel::Elastic));
    for (MaterialModel m : {MaterialModel::Water, MaterialModel::Snow, MaterialModel::FixedCorotated,
                            MaterialModel::NeoHookean}) {
        CHECK(hasElasticEnergy(m));
        CHECK(solverSupports(SolverType::Mls, m));
    }
    CHECK_FALSE(solverSupports(SolverType::Mls, MaterialModel::Elastic));
    CHECK_FALSE(solverSupports(SolverType::Pbmpm, MaterialModel::NeoHookean));
}
