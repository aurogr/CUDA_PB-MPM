// Deterministic mode, metrics and rotated colliders. GPU tests need a CUDA device.

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <cmath>
#include <cstring>
#include <string>

#include "io/metrics.h"
#include "scene/scene.h"

using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;

namespace {

mpm::ParticleSnapshot run(const std::string& scene, const std::vector<std::string>& overrides, int steps)
{
    auto sim = mpm::scene::buildSimulation(mpm::scene::loadScene(std::string(MPM_SCENES_DIR) + "/" + scene, overrides));
    for (int i = 0; i < steps; ++i) sim->step();
    mpm::ParticleSnapshot snap;
    sim->download(snap);
    return snap;
}

bool bitwiseEqual(const mpm::ParticleSnapshot& a, const mpm::ParticleSnapshot& b)
{
    return a.x.size() == b.x.size() && std::memcmp(a.x.data(), b.x.data(), a.x.size() * sizeof(a.x[0])) == 0 &&
           std::memcmp(a.v.data(), b.v.data(), a.v.size() * sizeof(a.v[0])) == 0 &&
           std::memcmp(a.F.data(), b.F.data(), a.F.size() * sizeof(a.F[0])) == 0;
}

} // namespace

TEST_CASE("Deterministic mode reproduces runs bit for bit", "[gpu][determinism]")
{
    // Water splashes, which amplifies any difference in summation order.
    const std::string scene = GENERATE(std::string("legacy_2d.toml"), std::string("legacy_3d.toml"));
    INFO(scene);
    const std::vector<std::string> overrides = {"simulation.deterministic=true", "emitters.0.enabled=true"};
    auto a = run(scene, overrides, 300);
    auto b = run(scene, overrides, 300);
    CHECK(a.x.size() > 0);
    CHECK(bitwiseEqual(a, b));

    // Fixed-point accumulation changes rounding only: the bulk motion matches the float path.
    auto f = run(scene, {"emitters.0.enabled=true"}, 300);
    REQUIRE(f.x.size() == a.x.size());
    double comA = 0.0, comF = 0.0;
    for (size_t i = 0; i < a.x.size(); ++i) {
        comA += a.x[i][1];
        comF += f.x[i][1];
    }
    CHECK_THAT(comA / a.x.size(), WithinAbs(comF / f.x.size(), 2e-3));
}

TEST_CASE("Metrics of a known particle set", "[metrics]")
{
    mpm::ParticleSnapshot s;
    s.x = {{0, 1, 0}, {2, 3, 0}};
    s.v = {{1, 0, 0}, {0, -2, 0}};
    s.mass = {1.0f, 2.0f};
    s.material = {0, 0};
    s.F = {{2, 0, 0, 0, 0.5f, 0, 0, 0, 0}, {1, 0, 0, 0, 1, 0, 0, 0, 0}};
    mpm::SimParams p;
    p.dim = 2;
    mpm::MaterialParams elastic;
    elastic.model = mpm::MaterialModel::Elastic;
    auto m = mpm::io::computeMetrics(s, p, {elastic}, 0.5, 7);

    CHECK(m.particles == 2);
    CHECK_THAT(m.kineticEnergy, WithinAbs(0.5 * 1 * 1 + 0.5 * 2 * 4, 1e-9));
    // -sum m g.x with g = (0, -9.81): 9.81 * (1*1 + 2*3)
    CHECK_THAT(m.potentialEnergy, WithinRel(9.81 * 7, 1e-6));
    CHECK_THAT(m.momentum[0], WithinAbs(1.0, 1e-9));
    CHECK_THAT(m.momentum[1], WithinAbs(-4.0, 1e-9));
    // Lz = sum m (x vy - y vx) = 1 * (0 - 1) + 2 * (2 * -2 - 0)
    CHECK_THAT(m.angularMomentum[2], WithinAbs(-9.0, 1e-9));
    CHECK_THAT(m.centerOfMass[0], WithinAbs(4.0 / 3.0, 1e-9));
    CHECK_THAT(m.boundsMax[1], WithinAbs(3.0, 1e-9));
    CHECK_THAT(m.jMin, WithinAbs(1.0, 1e-6));
    CHECK_THAT(m.jMax, WithinAbs(1.0, 1e-6));
    CHECK(m.step == 7);
}

TEST_CASE("Particles slide down a rotated ramp", "[gpu][colliders]")
{
    // The ramp in elastic_ramp_3d slopes down towards +x: the block must move right and
    // down, and stay above the ramp surface.
    auto start = run("elastic_ramp_3d.toml", {}, 0);
    auto end = run("elastic_ramp_3d.toml", {}, 800);
    double x0 = 0, y0 = 0, x1 = 0, y1 = 0;
    for (size_t i = 0; i < start.x.size(); ++i) {
        x0 += start.x[i][0];
        y0 += start.x[i][1];
        x1 += end.x[i][0];
        y1 += end.x[i][1];
    }
    const double n = static_cast<double>(start.x.size());
    INFO("com x " << x0 / n << " -> " << x1 / n << ", y " << y0 / n << " -> " << y1 / n);
    CHECK(x1 / n > x0 / n + 0.1);
    CHECK(y1 / n < y0 / n - 0.05);
    // Without the rotation the block would land on a flat top at y = 0.34 and not slide.
    CHECK(std::fabs(end.x[0][2] - start.x[0][2]) < 0.05);
}
