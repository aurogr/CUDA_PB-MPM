#include "core/solvers/gridTransfer.h"

#include "core/cudaCheck.h"
#include "core/interpolation.h"
#include "core/solvers/collision.h"
#include "core/solvers/launch.h"

namespace mpm {
namespace {

// Mass at [0, n), field component a at [(1 + a) n, (2 + a) n). Integer addition is
// associative, so the sums do not depend on the order in which threads add.
struct FixedGrid {
    long long* data;
    float massScale;
    float valueScale;
};

__device__ inline void atomicAddFixed(long long* target, float value, float scale)
{
    long long v = llrintf(value * scale);
    atomicAdd(reinterpret_cast<unsigned long long*>(target), static_cast<unsigned long long>(v));
}

template <int D, bool Fixed>
__global__ void scatterKernel(ParticleView<D> p, const Vec<D>* a, const Mat<D>* A, GridView<D> g, FixedGrid fg)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.count) return;

    const Vec<D> x = p.x[i];
    const Vec<D> ap = a[i];
    const Mat<D> Ap = A[i];
    const float m = p.mass[i];
    const float invDx = 1.0f / g.dx;
    const QuadraticWeights<D> wq(x * invDx);

#pragma unroll
    for (int k = 0; k < kStencilSize<D>; ++k) {
        int o[D], node[D];
        QuadraticWeights<D>::offset(k, o);
        Vec<D> offset;
        for (int c = 0; c < D; ++c) {
            node[c] = wq.base[c] + o[c];
            offset[c] = node[c] * g.dx - x[c];
        }
        const int idx = g.index(node);
        const float wm = wq.weight(o) * m;
        const Vec<D> contribution = (ap + Ap * offset) * wm;
        if constexpr (Fixed) {
            atomicAddFixed(&fg.data[idx], wm, fg.massScale);
            for (int c = 0; c < D; ++c)
                atomicAddFixed(&fg.data[(1 + c) * g.nodeCount + idx], contribution[c], fg.valueScale);
        } else {
            atomicAdd(&g.mass[idx], wm);
            for (int c = 0; c < D; ++c) atomicAdd(&g.momentum[idx].c[c], contribution[c]);
        }
    }
}

template <int D, bool Fixed>
__global__ void updateNodesKernel(GridView<D> g, ColliderSet<D> colliders, float massThreshold, FixedGrid fg,
                                  Vec<D> increment, float lookahead)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= g.nodeCount) return;

    float m;
    Vec<D> sum;
    if constexpr (Fixed) {
        m = static_cast<float>(static_cast<double>(fg.data[i]) / fg.massScale);
        for (int c = 0; c < D; ++c)
            sum[c] = static_cast<float>(static_cast<double>(fg.data[(1 + c) * g.nodeCount + i]) / fg.valueScale);
    } else {
        m = g.mass[i];
        sum = g.momentum[i];
    }
    if (m < massThreshold) {
        g.momentum[i] = Vec<D>();
        return;
    }
    Vec<D> u = sum / m + increment;

    int c[D];
    g.coords(i, c);
    Vec<D> xi;
    for (int a = 0; a < D; ++a) xi[a] = c[a] * g.dx;
    collideGridNode(xi, u, lookahead, colliders, kRelativeEps * g.dx);
    g.momentum[i] = u;
}

template <int D>
__global__ void gatherKernel(ParticleView<D> p, Vec<D>* a, Mat<D>* A, GridView<D> g)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.count) return;

    const Vec<D> x = p.x[i];
    const float invDx = 1.0f / g.dx;
    const QuadraticWeights<D> wq(x * invDx);
    Vec<D> sum;
    Mat<D> b;

#pragma unroll
    for (int k = 0; k < kStencilSize<D>; ++k) {
        int o[D], node[D];
        QuadraticWeights<D>::offset(k, o);
        Vec<D> offset;
        for (int c = 0; c < D; ++c) {
            node[c] = wq.base[c] + o[c];
            offset[c] = node[c] * g.dx - x[c];
        }
        const Vec<D> wu = g.momentum[g.index(node)] * wq.weight(o);
        sum += wu;
        b += Mat<D>::outer(wu, offset);
    }
    a[i] = sum;
    // Quadratic B-splines: D_p^-1 = 4 / dx^2 * I.
    A[i] = b * (4.0f * invDx * invDx);
}

} // namespace

template <int D>
void GridTransfer<D>::initialize(const SimParams& params, float valueUnit)
{
    grid_.allocate(params.cells, params.dx);
    const float cellVolume = D == 2 ? params.dx * params.dx : params.dx * params.dx * params.dx;
    const float cellMass = 1000.0f * cellVolume; // a cell full of water
    massThreshold_ = params.gridMassThreshold > 0.0f ? params.gridMassThreshold : 1e-5f * cellMass;
    if (params.deterministic) {
        fixed_.allocate(static_cast<size_t>(1 + D) * grid_.nodeCount);
        // 2^40 units per water-filled cell: far finer than float resolution, and ~8e6 cell
        // masses (times valueUnit for the field) of headroom before int64 overflow.
        const float units = 1099511627776.0f;
        massScale_ = units / cellMass;
        valueScale_ = units / (cellMass * valueUnit);
    }
}

template <int D>
void GridTransfer<D>::scatter(const ParticleView<D>& p, const Vec<D>* a, const Mat<D>* A)
{
    GridView<D> g = GridView<D>::of(grid_);
    const FixedGrid fg{fixed_.data(), massScale_, valueScale_};
    if (fixed_.size() > 0) {
        fixed_.zero();
        scatterKernel<D, true><<<blocksFor(p.count), kBlock>>>(p, a, A, g, fg);
    } else {
        grid_.clear();
        scatterKernel<D, false><<<blocksFor(p.count), kBlock>>>(p, a, A, g, fg);
    }
    CUDA_CHECK_LAUNCH();
}

template <int D>
void GridTransfer<D>::updateNodes(ColliderSet<D> colliders, Vec<D> increment, float lookahead)
{
    GridView<D> g = GridView<D>::of(grid_);
    const FixedGrid fg{fixed_.data(), massScale_, valueScale_};
    const int blocks = blocksFor(g.nodeCount);
    if (fixed_.size() > 0)
        updateNodesKernel<D, true><<<blocks, kBlock>>>(g, colliders, massThreshold_, fg, increment, lookahead);
    else
        updateNodesKernel<D, false><<<blocks, kBlock>>>(g, colliders, massThreshold_, fg, increment, lookahead);
    CUDA_CHECK_LAUNCH();
}

template <int D>
void GridTransfer<D>::gather(const ParticleView<D>& p, Vec<D>* a, Mat<D>* A)
{
    gatherKernel<D><<<blocksFor(p.count), kBlock>>>(p, a, A, GridView<D>::of(grid_));
    CUDA_CHECK_LAUNCH();
}

template class GridTransfer<2>;
template class GridTransfer<3>;

} // namespace mpm
