// Regression test for the 2D/3D refactor: runs scenes/legacy_{2,3}d.toml through the new
// core and compares centre of mass, bounding box and mean speed with values recorded from the
// legacy code (tags legacy-2d and legacy-3d). The legacy apps ran headless with a fixed
// dt of 1 ms, the default material settings and no emitter; values are in SI units with
// dx = 1 / cellsY. Requires a CUDA device.

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <algorithm>
#include <cmath>
#include <vector>

#include "scene/scene.h"

namespace {

struct Reference {
    int dim;
    int material;
    int step;
    float com[3];
    float lo[3];
    float hi[3];
    float meanSpeed;
    int count;
};

// Columns: dim, material (0 water, 1 snow, 2 elastic), step, centre of mass, bbox min,
// bbox max, mean speed (m/s), particle count.
const Reference kReferences[] = {
    {2, 0, 500, {0.95959f, 0.21192f}, {0.04000f, 0.04000f}, {1.96000f, 0.95977f}, 1.18039f, 5025},
    {2, 0, 1000, {0.93211f, 0.21866f}, {0.04000f, 0.04000f}, {1.95998f, 0.79809f}, 0.57887f, 5025},
    {2, 1, 500, {0.99996f, 0.33173f}, {0.59732f, 0.04071f}, {1.40128f, 0.71700f}, 0.09807f, 5025},
    {2, 1, 1000, {0.99996f, 0.33200f}, {0.59735f, 0.04072f}, {1.40127f, 0.71765f}, 0.05214f, 5025},
    {2, 2, 500, {0.99970f, 0.40278f}, {0.59227f, 0.05155f}, {1.40575f, 0.79004f}, 0.09360f, 5025},
    {2, 2, 1000, {0.99879f, 0.46457f}, {0.59805f, 0.06629f}, {1.39828f, 0.86378f}, 0.44949f, 5025},
    {3, 0, 500, {0.99991f, 0.18819f, 0.49991f}, {0.08023f, 0.08102f, 0.08476f}, {1.91976f, 0.91124f, 0.91433f}, 0.95771f, 33401},
    {3, 0, 1000, {0.99976f, 0.18711f, 0.49962f}, {0.08000f, 0.08000f, 0.08535f}, {1.92000f, 0.58626f, 0.91427f}, 0.41998f, 33401},
    {3, 1, 500, {1.00017f, 0.48414f, 0.50001f}, {0.59674f, 0.08788f, 0.09544f}, {1.40275f, 0.88221f, 0.90683f}, 0.00168f, 33401},
    {3, 1, 1000, {1.00023f, 0.48444f, 0.50001f}, {0.59682f, 0.08791f, 0.09544f}, {1.40278f, 0.88248f, 0.90683f}, 0.01065f, 33401},
    {3, 2, 500, {1.00003f, 0.49381f, 0.50003f}, {0.59658f, 0.09242f, 0.09544f}, {1.40262f, 0.89077f, 0.90685f}, 0.07952f, 33401},
    {3, 2, 1000, {1.00003f, 0.49360f, 0.50000f}, {0.59659f, 0.09233f, 0.09542f}, {1.40260f, 0.89063f, 0.90684f}, 0.00148f, 33401},
};

struct Stats {
    float com[3] = {};
    float lo[3] = {1e9f, 1e9f, 1e9f};
    float hi[3] = {-1e9f, -1e9f, -1e9f};
    float meanSpeed = 0.0f;
    int count = 0;
};

Stats measure(const mpm::Simulation& sim)
{
    mpm::ParticleSnapshot snap;
    sim.download(snap, mpm::SnapshotFields::Kinematics);
    const std::vector<mpm::Float3>& x = snap.x;
    const std::vector<mpm::Float3>& v = snap.v;
    Stats s;
    s.count = static_cast<int>(x.size());
    double com[3] = {}, speed = 0.0;
    for (size_t p = 0; p < x.size(); ++p) {
        for (int i = 0; i < sim.dimension(); ++i) {
            com[i] += x[p][i];
            s.lo[i] = std::min(s.lo[i], x[p][i]);
            s.hi[i] = std::max(s.hi[i], x[p][i]);
        }
        speed += std::sqrt(v[p][0] * v[p][0] + v[p][1] * v[p][1] + v[p][2] * v[p][2]);
    }
    for (int i = 0; i < 3; ++i) s.com[i] = static_cast<float>(com[i] / s.count);
    s.meanSpeed = static_cast<float>(speed / s.count);
    return s;
}

const char* materialName(int m) { return m == 0 ? "water" : m == 1 ? "snow" : "elastic"; }

} // namespace

TEST_CASE("Legacy scenes match the legacy solver", "[gpu][regression]")
{
    const int dim = GENERATE(2, 3);
    const int material = GENERATE(0, 1, 2);
    INFO(dim << "D " << materialName(material));

    // At the time of the port the largest deviations were 0.1 mm (position), 0.2 mm (bbox)
    // and 3 mm/s (mean speed). Water splashes chaotically, so its trajectories can drift
    // apart faster on other GPUs or drivers; it gets a looser bound.
    const bool water = material == 0;
    const float posTol = water ? 0.005f : 0.0005f;
    const float bboxTol = water ? 0.02f : 0.001f;
    const float speedTol = water ? 0.05f : 0.01f;

    const std::string path = std::string(MPM_SCENES_DIR) + "/legacy_" + std::to_string(dim) + "d.toml";
    auto scene = mpm::scene::loadScene(path, {"bodies.0.material=" + std::string(materialName(material))});
    auto sim = mpm::scene::buildSimulation(scene);

    for (const Reference& ref : kReferences) {
        if (ref.dim != dim || ref.material != material) continue;
        while (sim->stepCount() < ref.step) sim->step();
        Stats s = measure(*sim);
        INFO("step " << ref.step);
        CHECK(s.count == ref.count);
        for (int i = 0; i < dim; ++i) {
            INFO("axis " << i << ": com " << s.com[i] << " vs " << ref.com[i] << ", bbox [" << s.lo[i] << ", "
                         << s.hi[i] << "] vs [" << ref.lo[i] << ", " << ref.hi[i] << "]");
            CHECK(std::fabs(s.com[i] - ref.com[i]) < posTol);
            CHECK(std::fabs(s.lo[i] - ref.lo[i]) < bboxTol);
            CHECK(std::fabs(s.hi[i] - ref.hi[i]) < bboxTol);
        }
        INFO("mean speed " << s.meanSpeed << " vs " << ref.meanSpeed);
        CHECK(std::fabs(s.meanSpeed - ref.meanSpeed) < speedTol);
    }
}
