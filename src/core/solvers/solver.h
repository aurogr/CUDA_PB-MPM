#pragma once

// Solver interface. A solver advances the canonical particle state (docs/CONVENTIONS.md) by
// one step; how it gets there (forces, constraint projection, Newton iterations) and any
// scratch state it needs (displacements, Lagrange multipliers) are its own business.
// See docs/SOLVERS.md for how the solver families share code.

#include <cuda_runtime.h>

#include <memory>
#include <vector>

#include "core/colliders.h"
#include "core/params.h"
#include "core/simulation.h"
#include "core/state.h"

namespace mpm {

// Records CUDA events between solver phases and sums the time spent in each phase.
class PhaseProfiler {
public:
    // Material: constraint projection (position-based) or stress evaluation (force-based).
    enum Phase { Material, P2G, Grid, G2P, Integrate, Count };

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

template <int D>
class Solver {
public:
    virtual ~Solver() = default;
    virtual void step(Particles<D>& particles, const MaterialTable& materials, ColliderSet<D> colliders,
                      const SimParams& params) = 0;

    PhaseProfiler profiler;
};

// Creates the solver selected by params.solver.
template <int D>
std::unique_ptr<Solver<D>> makeSolver(const SimParams& params);

} // namespace mpm
