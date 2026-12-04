// Scene features used by the benchmark scenes (scenes/bench/): domain size and explicit CFL
// in the simulation table, sticky colliders (clamps), body angular velocity and probes.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <cmath>
#include <limits>
#include <string>

#include "core/constitutive/hyperelastic.h"
#include "io/metrics.h"
#include "scene/scene.h"

using Catch::Matchers::ContainsSubstring;
using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;
using namespace mpm::scene;

namespace {

// A 2D beam clamped at its left end (x < 0.5 m), sticking out to x = 1.5 m.
const char* kBeam = R"(
[simulation]
dim = 2
domain = [2.0, 1.0]
dx = 0.0625
dt = 0.001
explicit_cfl = 0.5

[solver]
type = "mls"

[[materials]]
name = "beam"
model = "neo_hookean"
youngs_modulus = 2e5

[[colliders]]
shape = "box"
center = [0.25, 0.6]
half_extents = [0.25, 0.3]
sticky = true

[[bodies]]
shape = "box"
material = "beam"
center = [0.9, 0.6]
half_extents = [0.6, 0.1]
jitter = 0.0

[[probes]]
name = "tip"
center = [1.45, 0.6]
radius = 0.05
)";

std::string parseError(const std::string& text, const std::vector<std::string>& overrides = {})
{
    try {
        parseScene(text, overrides);
    } catch (const SceneError& e) {
        return e.what();
    }
    return "";
}

} // namespace

TEST_CASE("The grid can be given as a domain size", "[scene]")
{
    SceneDesc s = parseScene(kBeam);
    CHECK(s.sim.cells[0] == 32);
    CHECK(s.sim.cells[1] == 16);
    // Refining dx keeps the domain.
    SceneDesc fine = parseScene(kBeam, {"simulation.dx=0.03125"});
    CHECK(fine.sim.cells[0] == 64);
    CHECK(fine.sim.cells[1] == 32);

    CHECK_THAT(parseError(kBeam, {"simulation.dx=0.3"}), ContainsSubstring("whole number of cells"));
    CHECK_THAT(parseError(kBeam, {"simulation.cells=[32,16]"}), ContainsSubstring("either cells or domain"));
}

TEST_CASE("explicit_cfl sets the explicit time step from the wave speed", "[scene]")
{
    SceneDesc s = parseScene(kBeam, {"simulation.dt=0.01"});
    const float c = mpm::elasticWaveSpeed(s.materials[0].params);
    CHECK_THAT(s.sim.dt, WithinRel(0.5 * 0.0625 / c, 1e-5));
    CHECK(s.warnings.empty());
    // dt stays the cap.
    CHECK_THAT(parseScene(kBeam, {"simulation.dt=1e-4"}).sim.dt, WithinRel(1e-4, 1e-6));
    CHECK_THAT(parseScene(kBeam).sim.dt, WithinRel(1e-3, 1e-6));
    // Position-based solvers keep the given dt.
    SceneDesc pb = parseScene(kBeam, {"solver.type=pbmpm", "materials.beam.model=elastic"});
    CHECK_THAT(pb.sim.dt, WithinRel(1e-3, 1e-6));
}

TEST_CASE("Sticky colliders, angular velocity and probes are parsed", "[scene]")
{
    SceneDesc s = parseScene(kBeam, {"bodies.0.angular_velocity=2.0"});
    REQUIRE(s.colliders.size() == 1);
    CHECK(s.colliders[0].sticky);
    CHECK_THAT(s.bodies[0].angularVelocity[2], WithinAbs(2.0, 1e-6));
    REQUIRE(s.probes.size() == 1);
    CHECK(s.probes[0].name == "tip");
    CHECK_THAT(parseError(kBeam, {"probes.0.radius=0"}), ContainsSubstring("probes[0].radius"));
}

TEST_CASE("Metrics flag non-finite values", "[metrics]")
{
    mpm::io::Metrics m;
    CHECK(mpm::io::isFinite(m));
    m.kineticEnergy = std::numeric_limits<double>::quiet_NaN();
    CHECK_FALSE(mpm::io::isFinite(m));
    m.kineticEnergy = 1.0;
    m.jMax = std::numeric_limits<double>::infinity();
    CHECK_FALSE(mpm::io::isFinite(m));
}

TEST_CASE("Bodies start with the given angular velocity", "[scene][gpu]")
{
    SceneDesc s = parseScene(kBeam, {"bodies.0.angular_velocity=2.0", "bodies.0.velocity=[0.5,0.0]"});
    auto sim = buildSimulation(s);
    mpm::ParticleSnapshot snap;
    sim->download(snap);
    REQUIRE(!snap.x.empty());
    for (size_t i = 0; i < snap.x.size(); i += 17) {
        const float rx = snap.x[i][0] - 0.9f, ry = snap.x[i][1] - 0.6f;
        // v = v0 + omega z x r = (0.5 - 2 ry, 2 rx)
        CHECK_THAT(snap.v[i][0], WithinAbs(0.5 - 2.0 * ry, 1e-5));
        CHECK_THAT(snap.v[i][1], WithinAbs(2.0 * rx, 1e-5));
    }
}

TEST_CASE("Sticky colliders clamp material in both solver families", "[scene][gpu]")
{
    for (const char* solver : {"mls", "pbmpm"}) {
        INFO(solver);
        std::vector<std::string> overrides = {std::string("solver.type=") + solver};
        if (std::string(solver) == "pbmpm") overrides.push_back("materials.beam.model=elastic");
        SceneDesc s = parseScene(kBeam, overrides);
        auto sim = buildSimulation(s);
        mpm::ParticleSnapshot before, after;
        sim->download(before);
        const std::vector<int> tip = probeParticles(s.probes[0], before, 2);
        REQUIRE(!tip.empty());
        const int steps = static_cast<int>(0.3 / s.sim.dt);
        for (int i = 0; i < steps; ++i) sim->step();
        sim->download(after);

        // Particles well inside the clamp do not move; the beam is not pushed out of it.
        float clampedMove = 0.0f;
        int clamped = 0;
        for (size_t i = 0; i < before.x.size(); ++i) {
            if (before.x[i][0] > 0.4f) continue;
            ++clamped;
            clampedMove = std::max(clampedMove, std::hypot(after.x[i][0] - before.x[i][0], after.x[i][1] - before.x[i][1]));
        }
        CHECK(clamped > 0);
        CHECK(clampedMove < 1e-4f);
        // The free end sags under gravity.
        const double drop = mpm::io::meanPosition(before, tip)[1] - mpm::io::meanPosition(after, tip)[1];
        CHECK(drop > 0.01);
    }
}
