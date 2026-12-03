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

template <int D>
__global__ void p2gKernel(ParticleView<D> p, const Vec<D>* delta, const Mat<D>* dgrad, GridView<D> g)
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
        atomicAdd(&g.mass[idx], wm);
        for (int a = 0; a < D; ++a) atomicAdd(&g.momentum[idx].c[a], contribution[a]);
    }
}

template <int D>
__global__ void updateGridKernel(GridView<D> g, ColliderSet<D> colliders, float massThreshold)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= g.nodeCount) return;

    const float m = g.mass[i];
    if (m < massThreshold) {
        g.momentum[i] = Vec<D>();
        return;
    }
    Vec<D> di = g.momentum[i] / m;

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

template <int D>
void PbmpmSolver<D>::initialize(const SimParams& params)
{
    grid_.allocate(params.cells, params.dx);
    delta_.allocate(params.maxParticles);
    dgrad_.allocate(params.maxParticles);
    gridMassThreshold_ = params.gridMassThreshold > 0.0f
                             ? params.gridMassThreshold
                             : 1e-5f * 1000.0f * (D == 2 ? params.dx * params.dx : params.dx * params.dx * params.dx);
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

    beginStepKernel<D><<<pBlocks, kBlock>>>(p, delta_.data(), dgrad_.data(), params.dt);
    CUDA_CHECK_LAUNCH();

    for (int it = 0; it < params.solverIterations; ++it) {
        solveConstraintsKernel<D><<<pBlocks, kBlock>>>(p, dgrad_.data(), materials);
        CUDA_CHECK_LAUNCH();
        grid_.clear();
        p2gKernel<D><<<pBlocks, kBlock>>>(p, delta_.data(), dgrad_.data(), g);
        CUDA_CHECK_LAUNCH();
        updateGridKernel<D><<<gBlocks, kBlock>>>(g, colliders, gridMassThreshold_);
        CUDA_CHECK_LAUNCH();
        g2pKernel<D><<<pBlocks, kBlock>>>(p, delta_.data(), dgrad_.data(), g);
        CUDA_CHECK_LAUNCH();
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
}

template class PbmpmSolver<2>;
template class PbmpmSolver<3>;

} // namespace mpm
