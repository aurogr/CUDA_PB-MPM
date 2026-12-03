// 2D and 3D implementations of mpm::Simulation and the factory that picks one.

#include <algorithm>
#include <cstdio>
#include <vector>

#include "core/colliders.h"
#include "core/cudaCheck.h"
#include "core/pbmpm.h"
#include "core/simulation.h"
#include "core/state.h"

namespace mpm {
namespace {

template <int D>
Vec<D> toVec(const Float3& f)
{
    return Vec<D>::fromArray(f.data());
}

template <int D>
Float3 toFloat3(const Vec<D>& v)
{
    Float3 r{};
    for (int i = 0; i < D; ++i) r[i] = v[i];
    return r;
}

template <int D>
__global__ void renderExportKernel(const Vec<D>* x, const int32_t* material, int count, float4* outPos,
                                   uint32_t* outColor, MaterialPalette palette)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const Vec<D> p = x[i];
    outPos[i] = make_float4(p[0], p[1], D == 3 ? p[2] : 0.0f, 1.0f);
    if (outColor) outColor[i] = palette[material[i]];
}

template <int D>
class SimulationImpl final : public Simulation {
public:
    explicit SimulationImpl(const SimParams& params) : Simulation(params)
    {
        particles_.allocate(params.maxParticles);
        solver_.initialize(params);
    }

    void addCollider(const ColliderDesc& desc) override
    {
        Collider<D> c{};
        c.shape = desc.shape == ColliderDesc::Shape::Sphere ? 0 : 1;
        c.center = toVec<D>(desc.center);
        c.half = desc.shape == ColliderDesc::Shape::Sphere ? Vec<D>::splat(desc.radius) : toVec<D>(desc.halfExtents);
        c.rotation = desc.rotation;
        c.friction = desc.friction;
        colliders_.push_back(desc);
        hostColliders_.push_back(c);
        deviceColliders_.allocate(hostColliders_.size());
        deviceColliders_.upload(hostColliders_.data(), hostColliders_.size());
    }

    int addParticles(const ParticleBatch& batch) override
    {
        if (batch.material < 0 || batch.material >= materials_.count) {
            std::fprintf(stderr, "[mpm] addParticles: unknown material %d\n", batch.material);
            return 0;
        }
        const int room = particles_.capacity - particles_.count;
        const int n = std::min(static_cast<int>(batch.positions.size()), room);
        if (n < static_cast<int>(batch.positions.size()) && !warnedCapacity_) {
            std::fprintf(stderr, "[mpm] particle capacity (%d) reached; further particles are dropped\n",
                         particles_.capacity);
            warnedCapacity_ = true;
        }
        if (n <= 0) return 0;

        const int offset = particles_.count;
        const float mass = materials_.entries[batch.material].density * batch.volume;
        std::vector<Vec<D>> x(n);
        for (int i = 0; i < n; ++i) x[i] = toVec<D>(batch.positions[i]);
        std::vector<Vec<D>> v(n, toVec<D>(batch.velocity));
        std::vector<Mat<D>> zero(n), identity(n, Mat<D>::identity());
        std::vector<float> ones(n, 1.0f), masses(n, mass), volumes(n, batch.volume);
        std::vector<int32_t> material(n, batch.material);

        particles_.x.upload(x.data(), n, offset);
        particles_.v.upload(v.data(), n, offset);
        particles_.C.upload(zero.data(), n, offset);
        particles_.F.upload(identity.data(), n, offset);
        particles_.Fp.upload(identity.data(), n, offset);
        particles_.J.upload(ones.data(), n, offset);
        particles_.mass.upload(masses.data(), n, offset);
        particles_.volume0.upload(volumes.data(), n, offset);
        particles_.material.upload(material.data(), n, offset);
        particles_.count += n;
        return n;
    }

    int particleCount() const override { return particles_.count; }

    void downloadPositions(std::vector<Float3>& out) const override { download(particles_.x, out); }
    void downloadVelocities(std::vector<Float3>& out) const override { download(particles_.v, out); }

    int writeRenderPoints(float* deviceXyzw, uint32_t* deviceRgba, const MaterialPalette& palette) const override
    {
        const int n = particles_.count;
        if (n == 0) return 0;
        renderExportKernel<D><<<(n + 255) / 256, 256>>>(particles_.x.data(), particles_.material.data(), n,
                                                         reinterpret_cast<float4*>(deviceXyzw), deviceRgba, palette);
        CUDA_CHECK_LAUNCH();
        return n;
    }

protected:
    void advance() override
    {
        ColliderSet<D> set{deviceColliders_.data(), static_cast<int>(hostColliders_.size())};
        solver_.step(particles_, materials_, set, params_);
    }

private:
    void download(const DeviceBuffer<Vec<D>>& buffer, std::vector<Float3>& out) const
    {
        std::vector<Vec<D>> tmp(particles_.count);
        buffer.download(tmp.data(), tmp.size());
        out.resize(tmp.size());
        for (size_t i = 0; i < tmp.size(); ++i) out[i] = toFloat3(tmp[i]);
    }

    Particles<D> particles_;
    PbmpmSolver<D> solver_;
    std::vector<Collider<D>> hostColliders_;
    DeviceBuffer<Collider<D>> deviceColliders_;
    bool warnedCapacity_ = false;
};

} // namespace

std::unique_ptr<Simulation> Simulation::create(const SimParams& params)
{
    if (params.dim == 2) return std::make_unique<SimulationImpl<2>>(params);
    return std::make_unique<SimulationImpl<3>>(params);
}

} // namespace mpm
