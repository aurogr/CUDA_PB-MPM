// Scene file parsing and overrides (host only), plus building simulations (GPU).

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <filesystem>
#include <string>

#include "scene/scene.h"

using Catch::Matchers::ContainsSubstring;
using Catch::Matchers::WithinAbs;
using namespace mpm::scene;

namespace {

const char* kMinimal = R"(
name = "test"
[simulation]
dim = 2
cells = [32, 16]
dx = 0.1

[[materials]]
name = "jelly"
model = "elastic"

[[bodies]]
shape = "box"
material = "jelly"
center = [1.6, 0.8]
half_extents = [0.2, 0.2]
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

TEST_CASE("Minimal scene uses defaults", "[scene]")
{
    SceneDesc s = parseScene(kMinimal);
    CHECK(s.name == "test");
    CHECK(s.sim.dim == 2);
    CHECK(s.sim.cells[0] == 32);
    CHECK(s.sim.cells[1] == 16);
    CHECK_THAT(s.sim.dx, WithinAbs(0.1, 1e-7));
    CHECK_THAT(s.sim.gravity[1], WithinAbs(-9.81, 1e-6));
    CHECK(s.sim.solver == mpm::SolverType::Pbmpm);
    CHECK(s.sim.deterministic == false);
    REQUIRE(s.materials.size() == 1);
    CHECK(s.materials[0].params.model == mpm::MaterialModel::Elastic);
    REQUIRE(s.bodies.size() == 1);
    CHECK(s.bodies[0].shape == BodySpec::Shape::Box);
    CHECK_THAT(s.bodies[0].halfExtents[0], WithinAbs(0.2, 1e-6));
    CHECK(s.materialIndex("jelly") == 0);
}

TEST_CASE("Overrides edit values, create tables and find elements by name", "[scene]")
{
    SceneDesc s = parseScene(kMinimal, {"simulation.dt=0.0005", "solver.iterations=9", "materials.jelly.density=1200",
                                        "bodies.0.velocity=[1.0, 2.0]", "output.end_time=0.25"});
    CHECK_THAT(s.sim.dt, WithinAbs(0.0005, 1e-9));
    CHECK(s.sim.solverIterations == 9);
    CHECK_THAT(s.materials[0].params.density, WithinAbs(1200, 1e-3));
    CHECK_THAT(s.bodies[0].velocity[1], WithinAbs(2.0, 1e-6));
    CHECK_THAT(s.output.endTime, WithinAbs(0.25, 1e-9));
    // The resolved scene reflects the overrides and parses back to the same values.
    SceneDesc again = parseScene(s.resolvedToml);
    CHECK(again.sim.solverIterations == 9);
    CHECK_THAT(again.materials[0].params.density, WithinAbs(1200, 1e-3));
}

TEST_CASE("Bare override values are strings", "[scene]")
{
    SceneDesc s = parseScene(std::string(kMinimal) + R"(
[[materials]]
name = "goo"
model = "water"
)",
                             {"bodies.0.material=goo"});
    CHECK(s.bodies[0].material == "goo");
}

TEST_CASE("Scene errors name the offending key", "[scene]")
{
    CHECK_THAT(parseError(std::string(kMinimal) + "\n[solver]\niteratons = 3\n"), ContainsSubstring("solver.iteratons: unknown key"));
    CHECK_THAT(parseError(kMinimal, {"bodies.0.center=[1.0]"}), ContainsSubstring("bodies[0].center"));
    CHECK_THAT(parseError(kMinimal, {"bodies.0.material=steel"}), ContainsSubstring("unknown material 'steel'"));
    CHECK_THAT(parseError(kMinimal, {"materials.0.model=lava"}), ContainsSubstring("unknown model 'lava'"));
    CHECK_THAT(parseError(kMinimal, {"solver.type=flip"}), ContainsSubstring("unknown solver"));
    CHECK_THAT(parseError(kMinimal, {"simulation.dim=4"}), ContainsSubstring("simulation.dim"));
    CHECK_THAT(parseError(kMinimal, {"bodies.5.radius=1"}), ContainsSubstring("index out of range"));
    CHECK_THAT(parseError(kMinimal, {"novalue"}), ContainsSubstring("expected key=value"));
    CHECK_THAT(parseError("[simulation\n"), ContainsSubstring("scene:1"));
}

TEST_CASE("Every scene in scenes/ (and subfolders) parses", "[scene]")
{
    int count = 0;
    for (const auto& entry : std::filesystem::recursive_directory_iterator(MPM_SCENES_DIR)) {
        if (entry.path().extension() != ".toml") continue;
        INFO(entry.path().string());
        CHECK_NOTHROW(loadScene(entry.path()));
        ++count;
    }
    CHECK(count >= 12);
}

TEST_CASE("Scenes build simulations with the expected contents", "[scene][gpu]")
{
    SceneDesc s = parseScene(kMinimal);
    auto sim = buildSimulation(s);
    CHECK(sim->dimension() == 2);
    CHECK(sim->materialCount() == 1);
    // A 0.4 m box at dx 0.1 m and 2 particles per cell: 8 x 8 particles.
    CHECK(sim->particleCount() == 64);

    auto legacy = buildSimulation(loadScene(std::string(MPM_SCENES_DIR) + "/legacy_2d.toml"));
    CHECK(legacy->particleCount() == 5025);
    CHECK(legacy->colliders().size() == 6); // 4 walls + 2 spheres
    CHECK(legacy->emitterCount() == 1);
    CHECK_FALSE(legacy->emitter(0).enabled);
}
