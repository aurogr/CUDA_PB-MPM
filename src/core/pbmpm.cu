#include "core/pbmpm.h"

#include <cuda_runtime.h>

#include "core/cudaCheck.h"
#include "core/interpolation.h"
#include "core/pbmpmMaterials.h"

namespace mpm {
namespace {

constexpr int kBlock = 256;

int blocksFor(int n) { return (n + kBlock - 1) / kBlock; }

// Lengths below this fraction of dx count as zero in the collision code.
constexpr float kRelativeEps = 1e-5f;

// --- Collisions ---

// Projects a grid node's displacement so the node does not move into a collider,
// with Coulomb friction on the tangential part.
template <int D>
__device__ void collideGridNode(const Vec<D>& xi, Vec<D>& di, ColliderSet<D> colliders, float eps)
{
    for (int c = 0; c < colliders.count; ++c) {
        const Collider<D> obj = colliders.items[c];
        float phi;
        Vec<D> n;
        colliderDistance(obj, xi + di, eps, phi, n);
        if (phi > 0.0f) continue;

        float vn = di.dot(n);
        if (vn >= 0.0f) continue;
        Vec<D> dt = di - n * vn;
        float dtLen = dt.length();
        if (dtLen > eps) {
            float limit = obj.friction * -vn;
            if (dtLen <= limit)
                dt = Vec<D>();
            else
                dt -= dt / dtLen * limit;
        }
        di = dt;
    }
}

// Moves a particle that ended up inside a collider back to the surface and removes its
// inward displacement.
template <int D>
__device__ void pushOutOfColliders(Vec<D>& x, Vec<D>& delta, ColliderSet<D> colliders, float eps)
{
    for (int c = 0; c < colliders.count; ++c) {
        float phi;
        Vec<D> n;
        colliderDistance(colliders.items[c], x, eps, phi, n);
        if (phi >= 0.0f) continue;
        x += n * -phi;
        float vn = delta.dot(n);
        if (vn < 0.0f) {
            delta -= n * vn;
            delta *= 0.95f;
        }
    }
}

// --- Kernels ---

template <int D>
__global__ void beginStepKernel(ParticleView<D> p, Vec<D>* delta, Mat<D>* dgrad, float dt)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.count) return;
    delta[i] = p.v[i] * dt;
    dgrad[i] = p.C[i] * dt;
}

template <int D>
__global__ void solveConstraintsKernel(ParticleView<D> p, Mat<D>* dgrad, MaterialTable materials)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.count) return;
    const MaterialParams& mat = materials.entries[p.material[i]];
    Mat<D> d = dgrad[i];
    switch (mat.model) {
    case MaterialModel::Water: pbmpm::projectWater(mat, p.J[i], d); break;
    case MaterialModel::Snow: pbmpm::projectSnow(mat, p.Fp[i], p.F[i], d); break;
    case MaterialModel::Elastic: pbmpm::projectElastic(mat, p.F[i], d); break;
    }
    dgrad[i] = d;
}

// Fixed-point grid accumulators (deterministic mode): mass at [0, n), momentum component a
// at [(1 + a) n, (2 + a) n). Integer addition is associative, so the sums do not depend on
// the order in which threads add their contributions.
struct FixedGrid {
    long long* data;
    float massScale;
    float momentumScale;
};

__device__ inline void atomicAddFixed(long long* target, float value, float scale)
{
    long long v = llrintf(value * scale);
    atomicAdd(reinterpret_cast<unsigned long long*>(target), static_cast<unsigned long long>(v));
}

template <int D, bool Fixed>
__global__ void p2gKernel(ParticleView<D> p, const Vec<D>* delta, const Mat<D>* dgrad, GridView<D> g, FixedGrid fg)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.count) return;

    const Vec<D> x = p.x[i];
    const Vec<D> d = delta[i];
    const Mat<D> dg = dgrad[i];
    const float m = p.mass[i];
    const float invDx = 1.0f / g.dx;
    const QuadraticWeights<D> wq(x * invDx);

#pragma unroll
    for (int k = 0; k < kStencilSize<D>; ++k) {
        int o[D], node[D];
        QuadraticWeights<D>::offset(k, o);
        Vec<D> offset;
        for (int a = 0; a < D; ++a) {
            node[a] = wq.base[a] + o[a];
            offset[a] = node[a] * g.dx - x[a];
        }
        const int idx = g.index(node);
        const float wm = wq.weight(o) * m;
        // APIC-style transfer of the displacement field.
        const Vec<D> contribution = (d + dg * offset) * wm;
        if constexpr (Fixed) {
            atomicAddFixed(&fg.data[idx], wm, fg.massScale);
            for (int a = 0; a < D; ++a)
                atomicAddFixed(&fg.data[(1 + a) * g.nodeCount + idx], contribution[a], fg.momentumScale);
        } else {
            atomicAdd(&g.mass[idx], wm);
            for (int a = 0; a < D; ++a) atomicAdd(&g.momentum[idx].c[a], contribution[a]);
        }
    }
}

template <int D, bool Fixed>
__global__ void updateGridKernel(GridView<D> g, ColliderSet<D> colliders, float massThreshold, FixedGrid fg)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= g.nodeCount) return;

    float m;
    Vec<D> momentum;
    if constexpr (Fixed) {
        m = static_cast<float>(static_cast<double>(fg.data[i]) / fg.massScale);
        for (int a = 0; a < D; ++a)
            momentum[a] = static_cast<float>(static_cast<double>(fg.data[(1 + a) * g.nodeCount + i]) / fg.momentumScale);
    } else {
        m = g.mass[i];
        momentum = g.momentum[i];
    }
    if (m < massThreshold) {
        g.momentum[i] = Vec<D>();
        return;
    }
    Vec<D> di = momentum / m;

    int c[D];
    g.coords(i, c);
    Vec<D> xi;
    for (int a = 0; a < D; ++a) xi[a] = c[a] * g.dx;
    collideGridNode(xi, di, colliders, kRelativeEps * g.dx);
    g.momentum[i] = di;
}

template <int D>
__global__ void g2pKernel(ParticleView<D> p, Vec<D>* delta, Mat<D>* dgrad, GridView<D> g)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.count) return;

    const Vec<D> x = p.x[i];
    const float invDx = 1.0f / g.dx;
    const QuadraticWeights<D> wq(x * invDx);
    Vec<D> d;
    Mat<D> b;

#pragma unroll
    for (int k = 0; k < kStencilSize<D>; ++k) {
        int o[D], node[D];
        QuadraticWeights<D>::offset(k, o);
        Vec<D> offset;
        for (int a = 0; a < D; ++a) {
            node[a] = wq.base[a] + o[a];
            offset[a] = node[a] * g.dx - x[a];
        }
        const Vec<D> wd = g.momentum[g.index(node)] * wq.weight(o);
        d += wd;
        b += Mat<D>::outer(wd, offset);
    }
    delta[i] = d;
    // Quadratic B-splines: D_p^-1 = 4 / dx^2 * I.
    dgrad[i] = b * (4.0f * invDx * invDx);
}

template <int D>
__global__ void integrateKernel(ParticleView<D> p, const Vec<D>* delta, const Mat<D>* dgrad, MaterialTable materials,
                                ColliderSet<D> colliders, Vec<D> gravityStep, float dt, float lo, Vec<D> hi, float dx)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.count) return;

    Vec<D> x = p.x[i] + delta[i];
    // Gravity enters the displacement of the next step (g * dt^2).
    Vec<D> d = delta[i] + gravityStep;
    pushOutOfColliders(x, d, colliders, kRelativeEps * dx);
    // Keep the particle's stencil inside the grid.
    for (int a = 0; a < D; ++a) x[a] = fminf(fmaxf(x[a], lo), hi[a]);
    p.x[i] = x;

    const Mat<D> dg = dgrad[i];
    const MaterialParams& mat = materials.entries[p.material[i]];
    switch (mat.model) {
    case MaterialModel::Water: pbmpm::updateWater(p.J[i], dg); break;
    case MaterialModel::Snow: pbmpm::updateSnow(mat, p.Fp[i], p.F[i], dg); break;
    case MaterialModel::Elastic: pbmpm::updateElastic(p.F[i], dg); break;
    }

    const float invDt = 1.0f / dt;
    p.v[i] = d * invDt;
    p.C[i] = dg * invDt;
}

} // namespace

// --- Profiler ---

PhaseProfiler::~PhaseProfiler()
{
    for (cudaEvent_t e : events_) cudaEventDestroy(e);
}

cudaEvent_t PhaseProfiler::event(size_t i)
{
    while (events_.size() <= i) {
        cudaEvent_t e;
        CUDA_CHECK(cudaEventCreate(&e));
        events_.push_back(e);
    }
    return events_[i];
}

void PhaseProfiler::begin(bool enabled)
{
    enabled_ = enabled;
    phases_.clear();
    if (enabled_) CUDA_CHECK(cudaEventRecord(event(0)));
}

void PhaseProfiler::mark(Phase phase)
{
    if (!enabled_) return;
    phases_.push_back(phase);
    CUDA_CHECK(cudaEventRecord(event(phases_.size())));
}

void PhaseProfiler::end()
{
    if (!enabled_) return;
    CUDA_CHECK(cudaEventSynchronize(event(phases_.size())));
    double sums[Count] = {};
    for (size_t i = 0; i < phases_.size(); ++i) {
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, event(i), event(i + 1)));
        sums[phases_[i]] += ms;
    }
    totals.constraints += sums[Constraints];
    totals.p2g += sums[P2G];
    totals.grid += sums[Grid];
    totals.g2p += sums[G2P];
    totals.integrate += sums[Integrate];
    ++totals.steps;
}

// --- Solver ---

template <int D>
void PbmpmSolver<D>::initialize(const SimParams& params)
{
    grid_.allocate(params.cells, params.dx);
    delta_.allocate(params.maxParticles);
    dgrad_.allocate(params.maxParticles);
    const float cellVolume = D == 2 ? params.dx * params.dx : params.dx * params.dx * params.dx;
    const float cellMass = 1000.0f * cellVolume; // a cell full of water
    gridMassThreshold_ = params.gridMassThreshold > 0.0f ? params.gridMassThreshold : 1e-5f * cellMass;
    if (params.deterministic) {
        fixed_.allocate(static_cast<size_t>(1 + D) * grid_.nodeCount);
        // 2^40 units per water-filled cell: far finer than float resolution, and ~8e6 cell
        // masses (times dx for momentum) of headroom before int64 overflow.
        const float units = 1099511627776.0f;
        massScale_ = units / cellMass;
        momentumScale_ = units / (cellMass * params.dx);
    }
}

template <int D>
void PbmpmSolver<D>::step(Particles<D>& particles, const MaterialTable& materials, ColliderSet<D> colliders,
                          const SimParams& params)
{
    if (particles.count == 0) return;

    ParticleView<D> p = ParticleView<D>::of(particles);
    GridView<D> g = GridView<D>::of(grid_);
    const int pBlocks = blocksFor(p.count);
    const int gBlocks = blocksFor(g.nodeCount);
    const bool fixed = fixed_.size() > 0;
    const FixedGrid fg{fixed_.data(), massScale_, momentumScale_};

    profiler.begin(params.profile);
    beginStepKernel<D><<<pBlocks, kBlock>>>(p, delta_.data(), dgrad_.data(), params.dt);
    CUDA_CHECK_LAUNCH();
    profiler.mark(PhaseProfiler::Integrate);

    for (int it = 0; it < params.solverIterations; ++it) {
        solveConstraintsKernel<D><<<pBlocks, kBlock>>>(p, dgrad_.data(), materials);
        CUDA_CHECK_LAUNCH();
        profiler.mark(PhaseProfiler::Constraints);
        if (fixed) {
            fixed_.zero();
            p2gKernel<D, true><<<pBlocks, kBlock>>>(p, delta_.data(), dgrad_.data(), g, fg);
        } else {
            grid_.clear();
            p2gKernel<D, false><<<pBlocks, kBlock>>>(p, delta_.data(), dgrad_.data(), g, fg);
        }
        CUDA_CHECK_LAUNCH();
        profiler.mark(PhaseProfiler::P2G);
        if (fixed)
            updateGridKernel<D, true><<<gBlocks, kBlock>>>(g, colliders, gridMassThreshold_, fg);
        else
            updateGridKernel<D, false><<<gBlocks, kBlock>>>(g, colliders, gridMassThreshold_, fg);
        CUDA_CHECK_LAUNCH();
        profiler.mark(PhaseProfiler::Grid);
        g2pKernel<D><<<pBlocks, kBlock>>>(p, delta_.data(), dgrad_.data(), g);
        CUDA_CHECK_LAUNCH();
        profiler.mark(PhaseProfiler::G2P);
    }

    Vec<D> gravityStep, hi;
    const float dt2 = params.dt * params.dt;
    // The 1.5-cell margin keeps the quadratic stencil inside the grid.
    const float lo = 1.5f * params.dx;
    for (int a = 0; a < D; ++a) {
        gravityStep[a] = params.gravity[a] * dt2;
        hi[a] = (params.cells[a] - 1.5f) * params.dx;
    }
    integrateKernel<D><<<pBlocks, kBlock>>>(p, delta_.data(), dgrad_.data(), materials, colliders, gravityStep,
                                            params.dt, lo, hi, params.dx);
    CUDA_CHECK_LAUNCH();
    profiler.mark(PhaseProfiler::Integrate);
    profiler.end();
}

template class PbmpmSolver<2>;
template class PbmpmSolver<3>;

} // namespace mpm
