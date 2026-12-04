#include "core/particleSort.h"

#include <cub/device/device_radix_sort.cuh>

#include <utility>

#include "core/cudaCheck.h"
#include "core/solvers/launch.h"

namespace mpm {
namespace {

template <int D>
__global__ void cellKeysKernel(const Vec<D>* x, int count, int nodes0, int nodes1, int nodesLast, float invDx,
                               uint32_t* keys, int32_t* order)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int n[3] = {nodes0, nodes1, nodesLast};
    // Base node of the quadratic stencil, as in QuadraticWeights.
    uint32_t key = 0;
    for (int a = D - 1; a >= 0; --a) {
        int b = static_cast<int>(floorf(x[i][a] * invDx - 0.5f));
        b = min(max(b, 0), n[a] - 1);
        key = key * static_cast<uint32_t>(n[a]) + static_cast<uint32_t>(b);
    }
    keys[i] = key;
    order[i] = i;
}

template <typename T>
__global__ void gatherKernel(const T* in, const int32_t* order, int count, T* out)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = in[order[i]];
}

int bitsFor(uint32_t maxValue)
{
    int bits = 1;
    while (bits < 32 && (maxValue >> bits) != 0) ++bits;
    return bits;
}

} // namespace

template <int D>
template <typename T>
void ParticleSorter<D>::permute(DeviceBuffer<T>& data, DeviceBuffer<T>& scratch, int count)
{
    if (scratch.size() < data.size()) scratch.allocate(data.size());
    gatherKernel<T><<<blocksFor(count), kBlock>>>(data.data(), sortedOrder_.data(), count, scratch.data());
    CUDA_CHECK_LAUNCH();
    std::swap(data, scratch);
}

template <int D>
void ParticleSorter<D>::sort(Particles<D>& p, const SimParams& params)
{
    const int n = p.count;
    if (n < 2) return;
    if (keys_.size() < static_cast<size_t>(p.capacity)) {
        keys_.allocate(p.capacity);
        sortedKeys_.allocate(p.capacity);
        order_.allocate(p.capacity);
        sortedOrder_.allocate(p.capacity);
    }

    int nodes[3] = {1, 1, 1};
    uint32_t nodeCount = 1;
    for (int a = 0; a < D; ++a) {
        nodes[a] = params.cells[a] + 1;
        nodeCount *= static_cast<uint32_t>(nodes[a]);
    }
    cellKeysKernel<D><<<blocksFor(n), kBlock>>>(p.x.data(), n, nodes[0], nodes[1], nodes[D - 1], 1.0f / params.dx,
                                                 keys_.data(), order_.data());
    CUDA_CHECK_LAUNCH();

    // Only the bits a node index can use: fewer radix passes.
    const int endBit = bitsFor(nodeCount - 1);
    size_t tempBytes = 0;
    CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, tempBytes, keys_.data(), sortedKeys_.data(), order_.data(),
                                               sortedOrder_.data(), n, 0, endBit));
    if (temp_.size() < tempBytes) temp_.allocate(tempBytes);
    CUDA_CHECK(cub::DeviceRadixSort::SortPairs(temp_.data(), tempBytes, keys_.data(), sortedKeys_.data(),
                                               order_.data(), sortedOrder_.data(), n, 0, endBit));

    permute(p.x, vecScratch_, n);
    permute(p.v, vecScratch_, n);
    permute(p.C, matScratch_, n);
    permute(p.F, matScratch_, n);
    permute(p.Fp, matScratch_, n);
    permute(p.J, floatScratch_, n);
    permute(p.mass, floatScratch_, n);
    permute(p.volume0, floatScratch_, n);
    permute(p.material, intScratch_, n);
    permute(p.id, intScratch_, n);
}

template class ParticleSorter<2>;
template class ParticleSorter<3>;

} // namespace mpm
