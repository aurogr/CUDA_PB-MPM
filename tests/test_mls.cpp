// Explicit MLS-MPM against physics it must reproduce. GPU tests need a CUDA device.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>

#include "io/metrics.h"
#include "scene/scene.h"

using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;

namespace {

struct Run {
    mpm::scene::SceneDesc scene;
    std::unique_ptr<mpm::Simulation> sim;

    explicit Run(mpm::scene::SceneDesc s) : scene(std::move(s)), sim(mpm::scene::buildSimulation(scene)) {}

    void steps(int n)
    {
        for (int i = 0; i < n; ++i) sim->step();
    }

    mpm::ParticleSnapshot snapshot() const
    {
        mpm::ParticleSnapshot s;
        sim->download(s);
        return s;
    }

    mpm::io::Metrics metrics() const
    {
        std::vector<mpm::MaterialParams> materials;
        for (const auto& m : scene.materials) materials.push_back(m.params);
        return mpm::io::computeMetrics(snapshot(), scene.sim, materials, sim->time(), sim->stepCount());
    }
};

Run sceneRun(const std::string& file, const std::vector<std::string>& overrides = {})
{
    return Run(mpm::scene::loadScene(std::string(MPM_SCENES_DIR) + "/" + file, overrides));
}

double totalEnergy(const mpm::io::Metrics& m) { return m.kineticEnergy + m.potentialEnergy + m.elasticEnergy; }

} // namespace

TEST_CASE("MLS-MPM: a ball in free flight follows gravity and conserves energy", "[gpu][mls]")
{
    Run run = sceneRun("neohookean_drop_2d.toml");
    const auto m0 = run.metrics();
    double mass = 0.0;
    for (float m : run.snapshot().mass) mass += m;

    run.steps(800); // 0.2 s; the ball reaches the floor at about 0.28 s
    const auto m1 = run.metrics();
    const double t = m1.time;
    REQUIRE_THAT(t, WithinAbs(0.2, 1e-5));

    // Momentum: p(t) = p(0) + M g t.
    CHECK_THAT(m1.momentum[0], WithinRel(m0.momentum[0], 1e-3));
    CHECK_THAT(m1.momentum[1], WithinRel(m0.momentum[1] - mass * 9.81 * t, 1e-3));
    // A rigid motion stores no elastic energy, and total energy drifts by less than 0.1%.
    REQUIRE_FALSE(std::isnan(m1.elasticEnergy));
    CHECK(m1.elasticEnergy < 1e-3);
    CHECK_THAT(totalEnergy(m1), WithinRel(totalEnergy(m0), 1e-3));
}

TEST_CASE("MLS-MPM: an elastic ball bounces off the floor", "[gpu][mls]")
{
    Run run = sceneRun("neohookean_drop_2d.toml");
    const double e0 = totalEnergy(run.metrics());
    double minMomentumY = 0.0, maxElastic = 0.0;
    for (int k = 0; k < 16; ++k) { // 0.4 s in 25 ms chunks
        run.steps(100);
        const auto m = run.metrics();
        minMomentumY = std::min(minMomentumY, m.momentum[1]);
        maxElastic = std::max(maxElastic, m.elasticEnergy);
    }
    const auto end = run.metrics();
    INFO("min p_y " << minMomentumY << ", end p_y " << end.momentum[1] << ", max elastic " << maxElastic);
    CHECK(minMomentumY < 0.0);
    CHECK(end.momentum[1] > 0.0); // moving up again
    CHECK(maxElastic > 1.0);       // the impact compressed the ball
    // Contact dissipates energy; it never creates it.
    CHECK(totalEnergy(end) < e0);
}

TEST_CASE("MLS-MPM: deterministic mode reproduces runs bit for bit", "[gpu][mls][determinism]")
{
    auto final = [] {
        Run run = sceneRun("neohookean_drop_2d.toml", {"simulation.deterministic=true"});
        run.steps(1400); // through the first impact
        return run.snapshot();
    };
    const auto a = final(), b = final();
    REQUIRE(a.x.size() == b.x.size());
    CHECK(std::memcmp(a.x.data(), b.x.data(), a.x.size() * sizeof(a.x[0])) == 0);
    CHECK(std::memcmp(a.F.data(), b.F.data(), a.F.size() * sizeof(a.F[0])) == 0);
}

TEST_CASE("MLS-MPM: water and snow stay bounded", "[gpu][mls]")
{
    const char* text = R"(
name = "mls_water_snow"
[simulation]
dim = 2
cells = [64, 32]
dx = 0.03125
dt = 0.0002
[solver]
type = "mls"
[walls]
thickness = 0.0625
[[materials]]
name = "water"
model = "water"
bulk_modulus = 1e5
[[materials]]
name = "snow"
model = "snow"
density = 400
youngs_modulus = 1.4e5
poisson_ratio = 0.2
[[bodies]]
shape = "box"
material = "water"
center = [0.5, 0.215]   # resting on the floor (top of the wall at 0.0625)
half_extents = [0.4, 0.15]
[[bodies]]
shape = "ball"
material = "snow"
center = [1.4, 0.6]
radius = 0.15
velocity = [-2.0, 0.0]
)";
    Run run(mpm::scene::parseScene(text));
    REQUIRE(run.scene.warnings.empty());
    const double e0 = totalEnergy(run.metrics());
    run.steps(1500); // 0.3 s: the water slumps, the snow ball lands
    const auto s = run.snapshot();
    const auto m = run.metrics();

    bool finite = true, inside = true;
    for (const auto& x : s.x)
        for (int a = 0; a < 2; ++a) {
            finite = finite && std::isfinite(x[a]);
            inside = inside && x[a] > 0.0f && x[a] < (a == 0 ? 2.0f : 1.0f);
        }
    CHECK(finite);
    CHECK(inside);
    // Weakly compressible water: hydrostatic pressure rho g h / K compresses by up to 3% at
    // the bottom of the 0.3 m column; sloshing adds local peaks but nothing collapses.
    CHECK(m.jMean > 0.95);
    CHECK(m.jMean < 1.01);
    CHECK(m.jMin > 0.6);
    CHECK(m.jMax < 1.3);
    CHECK(totalEnergy(m) < e0);

    // The snow ball yields on landing: its plastic deformation is no longer the identity.
    double maxPlastic = 0.0;
    for (size_t i = 0; i < s.x.size(); ++i) {
        if (s.material[i] != 1) continue;
        const auto& fp = s.Fp[i];
        maxPlastic = std::max({maxPlastic, std::fabs(fp[0] - 1.0), std::fabs(fp[4] - 1.0), std::fabs(double(fp[1]))});
    }
    CHECK(maxPlastic > 1e-3);
}
