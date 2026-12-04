#include "core/cudaCheck.h"
#include "core/solvers/solver.h"

namespace mpm {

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
    totals.material += sums[Material];
    totals.p2g += sums[P2G];
    totals.grid += sums[Grid];
    totals.g2p += sums[G2P];
    totals.integrate += sums[Integrate];
    ++totals.steps;
}

} // namespace mpm
