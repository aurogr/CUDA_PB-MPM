#pragma once

#include <array>
#include <cstdint>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#include "core/simulation.h"

namespace mpm::io {

// Whole-system quantities at one instant, in SI units. Vectors have 3 components; in 2D the
// z components of linear quantities are zero and angular momentum is along z.
struct Metrics {
    double time = 0.0;
    int64_t step = 0;
    int particles = 0;
    double kineticEnergy = 0.0;
    // -sum(m g . x): gravitational potential energy relative to the origin.
    double potentialEnergy = 0.0;
    // sum(V0 * Psi): stored elastic energy of the models' energy densities. Only defined
    // when the solver applies forces derived from those energies (not PB-MPM, whose
    // constraints have no energy); NaN otherwise.
    double elasticEnergy = std::numeric_limits<double>::quiet_NaN();
    std::array<double, 3> momentum{};
    // sum(m x cross v) about the origin (translational part only; the affine APIC term is
    // not included).
    std::array<double, 3> angularMomentum{};
    std::array<double, 3> centerOfMass{};
    std::array<double, 3> boundsMin{};
    std::array<double, 3> boundsMax{};
    // Volume ratio J: det(F) for solids, the tracked J for water.
    double jMin = 0.0;
    double jMean = 0.0;
    double jMax = 0.0;
    // Mean position of each probe's particles (see MetricsWriter), filled in by the caller.
    std::vector<std::array<double, 3>> probes;
};

// Mean position of the given particles.
std::array<double, 3> meanPosition(const ParticleSnapshot& snapshot, const std::vector<int>& indices);

// False if any value is NaN or infinite: the simulation has diverged.
bool isFinite(const Metrics& m);

// Per-particle volume ratio J (see Metrics). materials[i] describes material id i.
std::vector<float> volumeRatios(const ParticleSnapshot& snapshot, int dim, const std::vector<MaterialParams>& materials);

// Needs a snapshot with all fields for J and the elastic energy.
Metrics computeMetrics(const ParticleSnapshot& snapshot, const SimParams& params,
                       const std::vector<MaterialParams>& materials, double time, int64_t step);

// Timing for the interval since the previous metrics row.
struct IntervalTiming {
    int64_t steps = 0;
    double wallMs = 0.0; // host wall time spent stepping
    PhaseTimings gpu;    // summed GPU phase times (zero unless profiling)
};

// Writes one CSV row per call to metrics.csv.
class MetricsWriter {
public:
    // probeNames: one probe_<name>_{x,y,z} column triple each, after the fixed columns.
    explicit MetricsWriter(const std::string& path, const std::vector<std::string>& probeNames = {});
    void write(const Metrics& m, const IntervalTiming& timing);

private:
    std::ofstream out_;
};

} // namespace mpm::io
