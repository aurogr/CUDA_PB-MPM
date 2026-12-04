// 2D and 3D implementations of mpm::Simulation and the factory that picks one.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <type_traits>
#include <vector>

#include "core/colliders.h"
#include "core/cudaCheck.h"
#include "core/particleSort.h"
#include "core/simulation.h"
#include "core/solvers/mls/mls.h"
#include "core/solvers/pbmpm/pbmpm.h"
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

// R = Rz * Ry * Rx from Euler angles (radians); 2D uses the z angle only.
template <int D>
Mat<D> rotationFromEuler(const Float3& e)
{
    Mat<D> r;
    if constexpr (D == 2) {
        float c = std::cos(e[2]), s = std::sin(e[2]);
        r(0, 0) = c;
        r(0, 1) = -s;
        r(1, 0) = s;
        r(1, 1) = c;
    } else {
        float cx = std::cos(e[0]), sx = std::sin(e[0]);
        float cy = std::cos(e[1]), sy = std::sin(e[1]);
        float cz = std::cos(e[2]), sz = std::sin(e[2]);
        Mat<3> rx = Mat<3>::identity(), ry = Mat<3>::identity(), rz = Mat<3>::identity();
        rx(1, 1) = cx;
        rx(1, 2) = -sx;
        rx(2, 1) = sx;
        rx(2, 2) = cx;
        ry(0, 0) = cy;
        ry(0, 2) = sy;
        ry(2, 0) = -sy;
        ry(2, 2) = cy;
        rz(0, 0) = cz;
        rz(0, 1) = -sz;
        rz(1, 0) = sz;
        rz(1, 1) = cz;
        r = rz * ry * rx;
    }
    return r;
}

template <int D>
std::array<float, 9> toArray9(const Mat<D>& m)
{
    std::array<float, 9> r{};
    for (int i = 0; i < D; ++i)
        for (int j = 0; j < D; ++j) r[i * 3 + j] = m(i, j);
    return r;
}

template <int D>
__global__ void renderDataKernel(ParticleView<D> p, MaterialTable materials, RenderScalar scalar, float4* outPos,
                                 int32_t* outMaterial)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.count) return;
    const Vec<D> x = p.x[i];
    const int32_t m = p.material[i];
    float s;
    if (scalar == RenderScalar::Speed) s = p.v[i].length();
    else s = materials.entries[m].model == MaterialModel::Water ? p.J[i] : p.F[i].det();
    outPos[i] = make_float4(x[0], x[1], D == 3 ? x[2] : 0.0f, s);
    outMaterial[i] = m;
}

template <int D>
class SimulationImpl final : public Simulation {
public:
    explicit SimulationImpl(const SimParams& params) : Simulation(params)
    {
        particles_.allocate(params.maxParticles);
        solver_ = makeSolver<D>(params);
    }

    void addCollider(const ColliderDesc& desc) override
    {
        Collider<D> c{};
        c.shape = desc.shape == ColliderDesc::Shape::Sphere ? 0 : 1;
        c.center = toVec<D>(desc.center);
        c.half = desc.shape == ColliderDesc::Shape::Sphere ? Vec<D>::splat(desc.radius) : toVec<D>(desc.halfExtents);
        c.rotation = rotationFromEuler<D>(desc.rotation);
        c.rotated = desc.rotation[0] != 0.0f || desc.rotation[1] != 0.0f || desc.rotation[2] != 0.0f;
        c.friction = desc.friction;
        c.sticky = desc.sticky ? 1 : 0;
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
        std::vector<Vec<D>> v(n);
        const Float3& w = batch.angularVelocity;
        for (int i = 0; i < n; ++i) {
            const Float3& p = batch.positions[i];
            const float r[3] = {p[0] - batch.center[0], p[1] - batch.center[1], D == 3 ? p[2] - batch.center[2] : 0.0f};
            const Float3 spin = {w[1] * r[2] - w[2] * r[1], w[2] * r[0] - w[0] * r[2], w[0] * r[1] - w[1] * r[0]};
            v[i] = toVec<D>(Float3{batch.velocity[0] + spin[0], batch.velocity[1] + spin[1], batch.velocity[2] + spin[2]});
        }
        std::vector<Mat<D>> zero(n), identity(n, Mat<D>::identity());
        std::vector<float> ones(n, 1.0f), masses(n, mass), volumes(n, batch.volume);
        std::vector<int32_t> material(n, batch.material);
        std::vector<int32_t> ids(n);
        for (int i = 0; i < n; ++i) ids[i] = offset + i;

        particles_.x.upload(x.data(), n, offset);
        particles_.v.upload(v.data(), n, offset);
        particles_.C.upload(zero.data(), n, offset);
        particles_.F.upload(identity.data(), n, offset);
        particles_.Fp.upload(identity.data(), n, offset);
        particles_.J.upload(ones.data(), n, offset);
        particles_.mass.upload(masses.data(), n, offset);
        particles_.volume0.upload(volumes.data(), n, offset);
        particles_.material.upload(material.data(), n, offset);
        particles_.id.upload(ids.data(), n, offset);
        particles_.count += n;
        return n;
    }

    int particleCount() const override { return particles_.count; }

    // Particles come back in creation order, whatever order sorting left them in.
    void download(ParticleSnapshot& out, SnapshotFields fields) const override
    {
        const size_t n = particles_.count;
        std::vector<int32_t> ids(n);
        particles_.id.download(ids.data(), n);
        auto toCreationOrder = [&](auto& v) {
            std::remove_reference_t<decltype(v)> sorted(v.size());
            for (size_t i = 0; i < n; ++i) sorted[ids[i]] = v[i];
            v.swap(sorted);
        };
        downloadVec(particles_.x, out.x);
        downloadVec(particles_.v, out.v);
        out.mass.resize(n);
        particles_.mass.download(out.mass.data(), n);
        out.material.resize(n);
        particles_.material.download(out.material.data(), n);
        toCreationOrder(out.x);
        toCreationOrder(out.v);
        toCreationOrder(out.mass);
        toCreationOrder(out.material);
        if (fields == SnapshotFields::Kinematics) {
            out.F.clear();
            out.Fp.clear();
            out.J.clear();
            return;
        }
        downloadMat(particles_.F, out.F);
        downloadMat(particles_.Fp, out.Fp);
        out.J.resize(n);
        particles_.J.download(out.J.data(), n);
        toCreationOrder(out.F);
        toCreationOrder(out.Fp);
        toCreationOrder(out.J);
    }

    void synchronize() const override { CUDA_CHECK(cudaDeviceSynchronize()); }

    PhaseTimings timings() const override { return solver_->profiler.totals; }
    void resetTimings() override { solver_->profiler.totals = PhaseTimings{}; }

    int writeRenderData(float* deviceXyzs, int32_t* deviceMaterial, RenderScalar scalar) const override
    {
        const int n = particles_.count;
        if (n == 0) return 0;
        // The kernel only reads the particles; ParticleView is non-const for the solvers.
        const ParticleView<D> view = ParticleView<D>::of(const_cast<Particles<D>&>(particles_));
        renderDataKernel<D><<<(n + 255) / 256, 256>>>(view, materials_, scalar, reinterpret_cast<float4*>(deviceXyzs),
                                                       deviceMaterial);
        CUDA_CHECK_LAUNCH();
        return n;
    }

protected:
    void advance() override
    {
        ColliderSet<D> set{deviceColliders_.data(), static_cast<int>(hostColliders_.size())};
        // Every sortInterval steps (emitted particles arrive unsorted, at the end).
        if (params_.sortInterval > 0 && sortCounter_++ % params_.sortInterval == 0) sorter_.sort(particles_, params_);
        solver_->step(particles_, materials_, set, params_);
    }

private:
    void downloadVec(const DeviceBuffer<Vec<D>>& buffer, std::vector<Float3>& out) const
    {
        std::vector<Vec<D>> tmp(particles_.count);
        buffer.download(tmp.data(), tmp.size());
        out.resize(tmp.size());
        for (size_t i = 0; i < tmp.size(); ++i) out[i] = toFloat3(tmp[i]);
    }

    void downloadMat(const DeviceBuffer<Mat<D>>& buffer, std::vector<std::array<float, 9>>& out) const
    {
        std::vector<Mat<D>> tmp(particles_.count);
        buffer.download(tmp.data(), tmp.size());
        out.resize(tmp.size());
        for (size_t i = 0; i < tmp.size(); ++i) out[i] = toArray9(tmp[i]);
    }

    Particles<D> particles_;
    std::unique_ptr<Solver<D>> solver_;
    ParticleSorter<D> sorter_;
    int64_t sortCounter_ = 0;
    std::vector<Collider<D>> hostColliders_;
    DeviceBuffer<Collider<D>> deviceColliders_;
    bool warnedCapacity_ = false;
};

} // namespace

template <int D>
std::unique_ptr<Solver<D>> makeSolver(const SimParams& params)
{
    switch (params.solver) {
    case SolverType::Mls: return std::make_unique<MlsSolver<D>>(params);
    case SolverType::Pbmpm: break;
    }
    return std::make_unique<PbmpmSolver<D>>(params);
}

template std::unique_ptr<Solver<2>> makeSolver<2>(const SimParams&);
template std::unique_ptr<Solver<3>> makeSolver<3>(const SimParams&);

std::unique_ptr<Simulation> Simulation::create(const SimParams& params)
{
    if (params.dim == 2) return std::make_unique<SimulationImpl<2>>(params);
    return std::make_unique<SimulationImpl<3>>(params);
}

} // namespace mpm
