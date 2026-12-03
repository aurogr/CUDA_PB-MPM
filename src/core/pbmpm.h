#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

#include "core/colliders.h"
#include "core/params.h"
#include "core/simulation.h"
#include "core/state.h"

namespace mpm {

// Records CUDA events between solver phases and sums the time spent in each phase.
class PhaseProfiler {
public:
    enum Phase { Constraints, P2G, Grid, G2P, Integrate, Count };

    PhaseProfiler() = default;
    ~PhaseProfiler();
    PhaseProfiler(const PhaseProfiler&) = delete;
    PhaseProfiler& operator=(const PhaseProfiler&) = delete;

    void begin(bool enabled);
    // Marks the end of a phase that started at the previous mark.
    void mark(Phase phase);
    // Waits for the step to finish and adds its phase times to the totals.
    void end();

    PhaseTimings totals;

private:
    cudaEvent_t event(size_t i);

    bool enabled_ = false;
    std::vector<cudaEvent_t> events_;
    std::vector<Phase> phases_;
};

// Position-based MPM solver. Works on the displacement form of the particle state
// (delta = v * dt, D = C * dt) for the duration of one step and converts back to
// velocities at the end, so the canonical state stays solver-independent.
template <int D>
class PbmpmSolver {
public:
    void initialize(const SimParams& params);
    void step(Particles<D>& particles, const MaterialTable& materials, ColliderSet<D> colliders, const SimParams& params);

    PhaseProfiler profiler;

private:
    Grid<D> grid_;
    DeviceBuffer<Vec<D>> delta_; // particle displacement for this step (m)
    DeviceBuffer<Mat<D>> dgrad_; // particle displacement gradient for this step
    // Fixed-point grid accumulators for deterministic mode: mass, then D momentum components.
    DeviceBuffer<long long> fixed_;
    float gridMassThreshold_ = 0.0f;
    float massScale_ = 0.0f;     // fixed-point units per kg
    float momentumScale_ = 0.0f; // fixed-point units per kg*m
};

extern template class PbmpmSolver<2>;
extern template class PbmpmSolver<3>;

} // namespace mpm
