// Host-side tests for the math helpers and interpolation weights. These functions are
// __host__ __device__, so the CPU results match what the kernels compute.

#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <array>
#include <cmath>
#include <random>

#include "core/interpolation.h"
#include "core/math.h"

using Catch::Matchers::WithinAbs;
using namespace mpm;

namespace {

constexpr float kTol = 1e-3f;

template <int D>
float maxAbsDiff(const Mat<D>& a, const Mat<D>& b)
{
    float m = 0.0f;
    for (int i = 0; i < D; ++i)
        for (int j = 0; j < D; ++j) m = std::fmax(m, std::fabs(a(i, j) - b(i, j)));
    return m;
}

// Rotation about a fixed axis (3D) or in the plane (2D).
template <int D>
Mat<D> rotation(float angle, int which)
{
    if constexpr (D == 2) {
        Mat<2> r;
        r(0, 0) = std::cos(angle);
        r(0, 1) = -std::sin(angle);
        r(1, 0) = std::sin(angle);
        r(1, 1) = std::cos(angle);
        return r;
    } else {
        Vec<3> a = which == 0 ? Vec<3>(1, 2, 3).normalized() : Vec<3>(-2, 1, 0.5f).normalized();
        float c = std::cos(angle), s = std::sin(angle), t = 1.0f - c;
        Mat<3> r;
        r(0, 0) = t * a[0] * a[0] + c;
        r(0, 1) = t * a[0] * a[1] - s * a[2];
        r(0, 2) = t * a[0] * a[2] + s * a[1];
        r(1, 0) = t * a[0] * a[1] + s * a[2];
        r(1, 1) = t * a[1] * a[1] + c;
        r(1, 2) = t * a[1] * a[2] - s * a[0];
        r(2, 0) = t * a[0] * a[2] - s * a[1];
        r(2, 1) = t * a[1] * a[2] + s * a[0];
        r(2, 2) = t * a[2] * a[2] + c;
        return r;
    }
}

// F = R1 * diag(sigma) * R2^T with known singular values.
template <int D>
Mat<D> deformation(const Vec<D>& sigma, float a1, float a2)
{
    return rotation<D>(a1, 0) * Mat<D>::diag(sigma) * rotation<D>(a2, 1).transpose();
}

template <int D>
Vec<D> vec(float a, float b, float c)
{
    if constexpr (D == 2)
        return Vec<2>(a, b);
    else
        return Vec<3>(a, b, c);
}

template <int D>
void checkSvd(const Mat<D>& f)
{
    Mat<D> u, v;
    Vec<D> s;
    svd(f, u, s, v);
    INFO("sigma = " << s[0] << ", " << s[1] << (D == 3 ? ", " + std::to_string(s[D - 1]) : ""));
    // Reconstruction, proper rotations, sorted values, sign only on the last one.
    CHECK(maxAbsDiff<D>(u.mulDiag(s) * v.transpose(), f) < kTol);
    CHECK(maxAbsDiff<D>(u.transpose() * u, Mat<D>::identity()) < kTol);
    CHECK(maxAbsDiff<D>(v.transpose() * v, Mat<D>::identity()) < kTol);
    CHECK_THAT(u.det(), WithinAbs(1.0f, kTol));
    CHECK_THAT(v.det(), WithinAbs(1.0f, kTol));
    for (int i = 0; i + 1 < D; ++i) CHECK(s[i] >= s[i + 1] - kTol);
    for (int i = 0; i + 1 < D; ++i) CHECK(s[i] >= -kTol);
    CHECK(std::fabs(s[D - 1]) <= s[D - 2] + kTol);
}

} // namespace

TEMPLATE_TEST_CASE_SIG("Determinant and inverse", "[math]", ((int D), D), 2, 3)
{
    Mat<D> f = deformation<D>(vec<D>(1.3f, 0.8f, 1.1f), 0.4f, -0.9f);
    float expected = D == 2 ? 1.3f * 0.8f : 1.3f * 0.8f * 1.1f;
    CHECK_THAT(f.det(), WithinAbs(expected, kTol));
    CHECK(maxAbsDiff<D>(f * f.inverse(), Mat<D>::identity()) < kTol);
}

TEMPLATE_TEST_CASE_SIG("SVD of known deformations", "[math][svd]", ((int D), D), 2, 3)
{
    auto sigma = GENERATE(std::array<float, 3>{1, 1, 1},               // rotation only
                          std::array<float, 3>{1.2f, 0.9f, 1.05f},     // mild
                          std::array<float, 3>{1.8f, 0.6f, 1.0f},      // moderate
                          std::array<float, 3>{8.0f, 0.1f, 1.0f},      // large stretch
                          std::array<float, 3>{1.0f, 1.0f, 0.999f},    // nearly repeated values
                          std::array<float, 3>{2.0f, 1e-4f, 1e-4f},    // nearly rank one
                          std::array<float, 3>{1.1f, -0.5f, 0.9f},     // inverted
                          std::array<float, 3>{0.0f, 0.0f, 0.0f});     // zero matrix
    float angle = GENERATE(0.0f, 0.7f, -2.3f);
    checkSvd<D>(deformation<D>(vec<D>(sigma[0], sigma[1], sigma[2]), angle, 0.5f * angle + 0.3f));
}

TEMPLATE_TEST_CASE_SIG("SVD of random matrices", "[math][svd]", ((int D), D), 2, 3)
{
    std::mt19937 gen(7);
    std::uniform_real_distribution<float> entry(-2.0f, 2.0f);
    for (int n = 0; n < 2000; ++n) {
        Mat<D> f;
        for (int i = 0; i < D; ++i)
            for (int j = 0; j < D; ++j) f(i, j) = entry(gen);
        checkSvd<D>(f);
    }
}

TEMPLATE_TEST_CASE_SIG("Polar decomposition", "[math][polar]", ((int D), D), 2, 3)
{
    Mat<D> f = deformation<D>(vec<D>(1.8f, 0.6f, 1.0f), 0.7f, 0.3f);
    Mat<D> r, s;
    polar(f, r, s);
    CHECK(maxAbsDiff<D>(r.transpose() * r, Mat<D>::identity()) < kTol);
    CHECK_THAT(r.det(), WithinAbs(1.0f, kTol));
    CHECK(maxAbsDiff<D>(s, s.transpose()) < kTol);
    CHECK(maxAbsDiff<D>(r * s, f) < kTol);
}

TEMPLATE_TEST_CASE_SIG("Quadratic B-spline weights", "[interpolation]", ((int D), D), 2, 3)
{
    std::mt19937 gen(42);
    std::uniform_real_distribution<float> pos(2.0f, 20.0f);
    for (int n = 0; n < 200; ++n) {
        Vec<D> xg;
        for (int i = 0; i < D; ++i) xg[i] = pos(gen);
        QuadraticWeights<D> wq(xg);

        float sum = 0.0f;
        Vec<D> firstMoment, gradSum;
        for (int k = 0; k < kStencilSize<D>; ++k) {
            int o[D];
            QuadraticWeights<D>::offset(k, o);
            float w = wq.weight(o);
            sum += w;
            for (int i = 0; i < D; ++i) firstMoment[i] += w * float(wq.base[i] + o[i] - xg[i]);
        }
        for (int k = 0; k < 3; ++k) gradSum += wq.dw[k];

        // Partition of unity and linear reproduction (needed for APIC).
        REQUIRE_THAT(sum, WithinAbs(1.0f, 1e-5f));
        REQUIRE(firstMoment.length() < 1e-4f);
        // The weight derivatives along each axis sum to zero.
        REQUIRE(gradSum.length() < 1e-5f);
    }
}
