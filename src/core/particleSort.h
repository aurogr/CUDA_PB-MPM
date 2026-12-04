#pragma once

// Reorders the particle arrays so that particles sharing a quadratic-stencil base node are
// contiguous, in grid order. With sorted particles, the threads of a warp mostly write the
// same grid nodes: P2G can then sum their contributions in registers before one atomic
// per node (gridTransfer.cu), and both transfers read the grid with better locality.
//
// Sorting only permutes particles; it does not change any particle's state. Particles keep
// their creation index in Particles::id, which Simulation::download uses to return them in
// a stable order.

#include <cstdint>

#include "core/deviceBuffer.h"
#include "core/math.h"
#include "core/params.h"
#include "core/state.h"

namespace mpm {

template <int D>
class ParticleSorter {
public:
    // Sorts particles by the linear index of their stencil base node (x fastest). The sort
    // is stable, so the order is reproducible run to run.
    void sort(Particles<D>& particles, const SimParams& params);

private:
    template <typename T>
    void permute(DeviceBuffer<T>& data, DeviceBuffer<T>& scratch, int count);

    DeviceBuffer<uint32_t> keys_, sortedKeys_;
    DeviceBuffer<int32_t> order_, sortedOrder_;
    DeviceBuffer<uint8_t> temp_;
    // One scratch array per element type, swapped with each permuted array in turn.
    DeviceBuffer<Vec<D>> vecScratch_;
    DeviceBuffer<Mat<D>> matScratch_;
    DeviceBuffer<float> floatScratch_;
    DeviceBuffer<int32_t> intScratch_;
};

extern template class ParticleSorter<2>;
extern template class ParticleSorter<3>;

} // namespace mpm
