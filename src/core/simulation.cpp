#include "core/simulation.h"

#include <cmath>
#include <stdexcept>
#include <string>

namespace mpm {

Simulation::Simulation(const SimParams& params) : params_(params)
{
    if (params_.dim != 2 && params_.dim != 3) throw std::invalid_argument("SimParams::dim must be 2 or 3");
}

int Simulation::addMaterial(const MaterialParams& material)
{
    if (materials_.count >= kMaxMaterials) throw std::length_error("too many materials");
    if (!solverSupports(params_.solver, material.model))
        throw std::invalid_argument(std::string("solver '") + solverName(params_.solver) +
                                    "' does not implement material model '" + modelName(material.model) + "'");
    materials_.entries[materials_.count] = material;
    return materials_.count++;
}

int Simulation::addEmitter(const EmitterDesc& emitter)
{
    EmitterState state{emitter, 0.0f, std::mt19937(emitter.seed)};
    emitters_.push_back(std::move(state));
    return static_cast<int>(emitters_.size()) - 1;
}

void Simulation::step()
{
    runEmitters();
    advance();
    time_ += params_.dt;
    ++steps_;
}

namespace {

Float3 normalize(Float3 v)
{
    float len = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    if (len < 1e-12f) return {1.0f, 0.0f, 0.0f};
    return {v[0] / len, v[1] / len, v[2] / len};
}

Float3 cross(const Float3& a, const Float3& b)
{
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}

} // namespace

void Simulation::runEmitters()
{
    const int dim = params_.dim;
    for (EmitterState& e : emitters_) {
        const EmitterDesc& d = e.desc;
        if (!d.enabled || d.spacing <= 0.0f) continue;

        Float3 dir = normalize(d.direction);
        if (dim == 2) dir[2] = 0.0f;
        // Axes spanning the emitter cross-section.
        Float3 a1, a2{};
        if (dim == 2) {
            a1 = {-dir[1], dir[0], 0.0f};
        } else {
            Float3 helper = std::fabs(dir[1]) < 0.9f ? Float3{0.0f, 1.0f, 0.0f} : Float3{1.0f, 0.0f, 0.0f};
            a1 = normalize(cross(dir, helper));
            a2 = cross(dir, a1);
        }

        // Emit one cross-section slice each time the stream has advanced by one spacing.
        e.travelled += d.speed * params_.dt;
        const int n = static_cast<int>(std::floor(d.radius / d.spacing));
        std::uniform_real_distribution<float> jitter(-0.5f * d.jitter * d.spacing, 0.5f * d.jitter * d.spacing);

        ParticleBatch batch;
        batch.material = d.material;
        batch.velocity = {dir[0] * d.speed, dir[1] * d.speed, dir[2] * d.speed};
        batch.volume = std::pow(d.spacing, static_cast<float>(dim));
        while (e.travelled >= d.spacing) {
            e.travelled -= d.spacing;
            const float along = e.travelled;
            for (int i = -n; i <= n; ++i) {
                for (int j = (dim == 2 ? 0 : -n); j <= (dim == 2 ? 0 : n); ++j) {
                    if (float(i * i + j * j) * d.spacing * d.spacing > d.radius * d.radius) continue;
                    float s1 = i * d.spacing + jitter(e.rng);
                    float s2 = dim == 3 ? j * d.spacing + jitter(e.rng) : 0.0f;
                    Float3 p;
                    for (int k = 0; k < 3; ++k) p[k] = d.origin[k] + dir[k] * along + a1[k] * s1 + a2[k] * s2;
                    batch.positions.push_back(p);
                }
            }
        }
        if (!batch.positions.empty()) addParticles(batch);
    }
}

} // namespace mpm
