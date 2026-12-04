// Sorting particles by cell (core/particleSort.h) is a pure reordering: snapshots come back
// in creation order, and in deterministic mode results are bit-identical whether particles
// are sorted every step, every few steps, or never. That also covers the warp-reduced P2G
// (gridTransfer.cu), which takes its reduction path only for sorted runs of particles.

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

#include "scene/scene.h"

namespace {

mpm::ParticleSnapshot runScene(const std::string& file, int steps, const std::vector<std::string>& overrides)
{
    auto scene = mpm::scene::loadScene(std::string(MPM_SCENES_DIR) + "/" + file, overrides);
    auto sim = mpm::scene::buildSimulation(scene);
    for (int i = 0; i < steps; ++i) sim->step();
    mpm::ParticleSnapshot s;
    sim->download(s);
    return s;
}

template <typename T>
bool sameBytes(const std::vector<T>& a, const std::vector<T>& b)
{
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

} // namespace

TEST_CASE("Sorting particles does not change deterministic results", "[gpu][sort][determinism]")
{
    // MLS-MPM through an impact (3D), and PB-MPM with water, snow and elastic material,
    // walls, sphere colliders and an emitter adding particles mid-run (2D).
    const std::vector<std::pair<std::string, int>> cases = {{"neohookean_drop_3d.toml", 400},
                                                            {"legacy_2d.toml", 400}};
    for (const auto& [file, steps] : cases) {
        INFO(file);
        std::vector<std::string> base = {"simulation.deterministic=true"};
        if (file == "legacy_2d.toml") base.push_back("emitters.0.enabled=true");
        auto with = [&](int interval) {
            auto o = base;
            o.push_back("simulation.sort_interval=" + std::to_string(interval));
            return runScene(file, steps, o);
        };
        const auto never = with(0), every = with(1), sometimes = with(7);
        REQUIRE(never.x.size() > 1000);
        for (const auto* s : {&every, &sometimes}) {
            CHECK(sameBytes(never.x, s->x));
            CHECK(sameBytes(never.v, s->v));
            CHECK(sameBytes(never.F, s->F));
            CHECK(sameBytes(never.J, s->J));
            CHECK(sameBytes(never.material, s->material));
        }
    }
}

TEST_CASE("Snapshots list particles in creation order after sorting", "[gpu][sort]")
{
    // Before any step, the snapshot is the sampled initial state; one sorted step later each
    // particle is still within a fraction of a cell of where it started.
    auto scene = mpm::scene::loadScene(std::string(MPM_SCENES_DIR) + "/neohookean_drop_3d.toml",
                                       {"simulation.sort_interval=1"});
    auto sim = mpm::scene::buildSimulation(scene);
    mpm::ParticleSnapshot before, after;
    sim->download(before);
    sim->step();
    sim->download(after);
    REQUIRE(before.x.size() == after.x.size());
    float largest = 0.0f;
    for (size_t i = 0; i < before.x.size(); ++i)
        for (int a = 0; a < 3; ++a) largest = std::max(largest, std::abs(after.x[i][a] - before.x[i][a]));
    CHECK(largest < 0.1f * scene.sim.dx);
}
