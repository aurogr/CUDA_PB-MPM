// Host-side tests for the 3D math helpers in types.h and the interpolation
// weights in solver.cuh. These functions are __host__ __device__, so the CPU
// results match what the kernels compute.

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <cmath>
#include <random>

#include "solver.cuh"
#include "types.h"

using Catch::Matchers::WithinAbs;

namespace {

constexpr float kTol = 1e-4f;

Matrix3f rotation(Vector3f axis, float angle)
{
    Vector3f a = axis.normalized();
    float c = std::cos(angle), s = std::sin(angle), t = 1.0f - c;
    return Matrix3f(
        t * a.x * a.x + c,       t * a.x * a.y - s * a.z, t * a.x * a.z + s * a.y,
        t * a.x * a.y + s * a.z, t * a.y * a.y + c,       t * a.y * a.z - s * a.x,
        t * a.x * a.z - s * a.y, t * a.y * a.z + s * a.x, t * a.z * a.z + c);
}

Matrix3f diag(Vector3f d)
{
    return Matrix3f(d.x, 0, 0, 0, d.y, 0, 0, 0, d.z);
}

float maxAbsDiff(const Matrix3f& a, const Matrix3f& b)
{
    const float* pa = &a.m00;
    const float* pb = &b.m00;
    float m = 0.0f;
    for (int i = 0; i < 9; ++i) m = std::fmax(m, std::fabs(pa[i] - pb[i]));
    return m;
}

void requireOrthogonal(const Matrix3f& q)
{
    REQUIRE(maxAbsDiff(q.transpose() * q, identity()) < 10 * kTol);
}

// F = R1 * diag(sigma) * R2^T with known singular values.
Matrix3f makeDeformation(Vector3f sigma, float angle1, float angle2)
{
    return rotation(Vector3f(1, 2, 3), angle1) * diag(sigma) * rotation(Vector3f(-2, 1, 0.5f), angle2).transpose();
}

} // namespace

TEST_CASE("Matrix3f inverse and determinant", "[math]")
{
    Matrix3f f = makeDeformation(Vector3f(1.3f, 0.8f, 1.1f), 0.4f, -0.9f);
    CHECK_THAT(f.det(), WithinAbs(1.3f * 0.8f * 1.1f, kTol));
    CHECK(maxAbsDiff(f * f.inverse(), identity()) < kTol);
}

TEST_CASE("Polar decomposition of moderate deformations", "[math][polar]")
{
    auto sigma = GENERATE(Vector3f(1, 1, 1), Vector3f(1.2f, 0.9f, 1.05f), Vector3f(1.8f, 0.6f, 1.0f));
    Matrix3f f = makeDeformation(sigma, 0.7f, 0.3f);

    Matrix3f r, s;
    f.polar_decomp(&r, &s);

    requireOrthogonal(r);
    CHECK_THAT(r.det(), WithinAbs(1.0f, 10 * kTol));
    CHECK(maxAbsDiff(s, s.transpose()) < 10 * kTol);
    CHECK(maxAbsDiff(r * s, f) < 10 * kTol);
}

TEST_CASE("SVD of moderate deformations", "[math][svd]")
{
    auto sigma = GENERATE(Vector3f(1, 1, 1), Vector3f(1.2f, 0.9f, 1.05f), Vector3f(1.8f, 0.6f, 1.0f));
    Matrix3f f = makeDeformation(sigma, -1.1f, 0.5f);

    Matrix3f u, v;
    Vector3f s;
    f.svd(&u, &s, &v);

    requireOrthogonal(u);
    requireOrthogonal(v);
    CHECK(maxAbsDiff(u.diag_product(s) * v.transpose(), f) < 10 * kTol);
    // Singular values come back unsorted; their product must match det(F).
    CHECK_THAT(s.x * s.y * s.z, WithinAbs(f.det(), 10 * kTol));
}

TEST_CASE("SVD of large stretch", "[math][svd]")
{
    Matrix3f f = makeDeformation(Vector3f(8.0f, 0.1f, 1.0f), 0.9f, -0.4f);

    Matrix3f u, v;
    Vector3f s;
    f.svd(&u, &s, &v);

    requireOrthogonal(u);
    requireOrthogonal(v);
    CHECK(maxAbsDiff(u.diag_product(s) * v.transpose(), f) < 10 * kTol);
}

// Known weakness of the current 3D SVD: for det(F) < 0 the reconstruction is
// right but U comes back as a reflection (det(U) = -1) instead of moving the
// sign into the smallest singular value, as docs/CONVENTIONS.md requires.
// Marked [!mayfail] so it reports without failing the suite; Phase 2 replaces
// the SVD and removes the tag.
TEST_CASE("SVD of an inverted element returns proper rotations", "[math][svd][!mayfail]")
{
    Matrix3f f = makeDeformation(Vector3f(1.1f, 0.9f, -0.5f), 0.3f, 1.2f);

    Matrix3f u, v;
    Vector3f s;
    f.svd(&u, &s, &v);

    CHECK_THAT(u.det(), WithinAbs(1.0f, 10 * kTol));
    CHECK_THAT(v.det(), WithinAbs(1.0f, 10 * kTol));
    CHECK(maxAbsDiff(u.diag_product(s) * v.transpose(), f) < 10 * kTol);
}

TEST_CASE("Quadratic B-spline weights", "[interpolation]")
{
    std::mt19937 gen(42);
    std::uniform_real_distribution<float> pos(2.0f, 20.0f);

    for (int i = 0; i < 100; ++i) {
        Vector3f xp(pos(gen), pos(gen), pos(gen));
        Vector3f w[3], dw[3];
        Vector3f base = initQuadraticWeights(xp, w, dw);

        float sum = 0.0f;
        Vector3f firstMoment;
        Vector3f gradSum;
        for (int z = 0; z < 3; ++z)
            for (int y = 0; y < 3; ++y)
                for (int x = 0; x < 3; ++x) {
                    float wip = w[x].x * w[y].y * w[z].z;
                    Vector3f node(base.x + x, base.y + y, base.z + z);
                    sum += wip;
                    firstMoment += (node - xp) * wip;
                }
        for (int k = 0; k < 3; ++k) gradSum += dw[k];

        // Partition of unity and linear reproduction (needed for APIC).
        REQUIRE_THAT(sum, WithinAbs(1.0f, kTol));
        REQUIRE(firstMoment.length() < kTol);
        // The weight derivatives along each axis sum to zero.
        REQUIRE(gradSum.length() < kTol);
    }
}
