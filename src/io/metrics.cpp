#include "io/metrics.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace mpm::io {

std::vector<float> volumeRatios(const ParticleSnapshot& s, int dim, const std::vector<MaterialModel>& models)
{
    std::vector<float> j(s.x.size(), 1.0f);
    if (s.F.size() != s.x.size()) return j;
    for (size_t i = 0; i < s.x.size(); ++i) {
        const int mat = s.material[i];
        if (mat >= 0 && mat < static_cast<int>(models.size()) && models[mat] == MaterialModel::Water && !s.J.empty()) {
            j[i] = s.J[i];
            continue;
        }
        const auto& f = s.F[i];
        if (dim == 2)
            j[i] = f[0] * f[4] - f[1] * f[3];
        else
            j[i] = f[0] * (f[4] * f[8] - f[5] * f[7]) - f[1] * (f[3] * f[8] - f[5] * f[6]) +
                   f[2] * (f[3] * f[7] - f[4] * f[6]);
    }
    return j;
}

Metrics computeMetrics(const ParticleSnapshot& s, const SimParams& params, const std::vector<MaterialModel>& models,
                       double time, int64_t step)
{
    Metrics m;
    m.time = time;
    m.step = step;
    m.particles = static_cast<int>(s.x.size());
    if (s.x.empty()) return m;

    const double inf = std::numeric_limits<double>::infinity();
    m.boundsMin = {inf, inf, inf};
    m.boundsMax = {-inf, -inf, -inf};
    double totalMass = 0.0;
    for (size_t i = 0; i < s.x.size(); ++i) {
        const double mass = s.mass[i];
        const auto& x = s.x[i];
        const auto& v = s.v[i];
        totalMass += mass;
        double v2 = 0.0, gx = 0.0;
        for (int a = 0; a < 3; ++a) {
            v2 += double(v[a]) * v[a];
            gx += double(params.gravity[a]) * x[a];
            m.momentum[a] += mass * v[a];
            m.centerOfMass[a] += mass * x[a];
            if (a < params.dim) {
                m.boundsMin[a] = std::min(m.boundsMin[a], double(x[a]));
                m.boundsMax[a] = std::max(m.boundsMax[a], double(x[a]));
            }
        }
        m.kineticEnergy += 0.5 * mass * v2;
        m.potentialEnergy -= mass * gx;
        m.angularMomentum[0] += mass * (double(x[1]) * v[2] - double(x[2]) * v[1]);
        m.angularMomentum[1] += mass * (double(x[2]) * v[0] - double(x[0]) * v[2]);
        m.angularMomentum[2] += mass * (double(x[0]) * v[1] - double(x[1]) * v[0]);
    }
    for (int a = 0; a < 3; ++a) {
        m.centerOfMass[a] /= totalMass;
        if (a >= params.dim) m.boundsMin[a] = m.boundsMax[a] = 0.0;
    }

    if (!s.F.empty()) {
        std::vector<float> j = volumeRatios(s, params.dim, models);
        m.jMin = inf;
        m.jMax = -inf;
        double sum = 0.0;
        for (float v : j) {
            m.jMin = std::min(m.jMin, double(v));
            m.jMax = std::max(m.jMax, double(v));
            sum += v;
        }
        m.jMean = sum / j.size();
    }
    return m;
}

MetricsWriter::MetricsWriter(const std::string& path) : out_(path)
{
    if (!out_) throw std::runtime_error("cannot write " + path);
    out_.precision(9);
    out_ << "time,step,particles,kinetic_energy,potential_energy,total_energy,"
            "momentum_x,momentum_y,momentum_z,angular_momentum_x,angular_momentum_y,angular_momentum_z,"
            "com_x,com_y,com_z,min_x,min_y,min_z,max_x,max_y,max_z,j_min,j_mean,j_max,"
            "interval_steps,wall_ms_per_step,gpu_ms_per_step,constraints_ms,p2g_ms,grid_ms,g2p_ms,integrate_ms\n";
}

void MetricsWriter::write(const Metrics& m, const IntervalTiming& t)
{
    out_ << m.time << ',' << m.step << ',' << m.particles << ',' << m.kineticEnergy << ',' << m.potentialEnergy << ','
         << m.kineticEnergy + m.potentialEnergy;
    for (double v : m.momentum) out_ << ',' << v;
    for (double v : m.angularMomentum) out_ << ',' << v;
    for (double v : m.centerOfMass) out_ << ',' << v;
    for (double v : m.boundsMin) out_ << ',' << v;
    for (double v : m.boundsMax) out_ << ',' << v;
    out_ << ',' << m.jMin << ',' << m.jMean << ',' << m.jMax;

    // Per-step averages over the interval; empty when no steps were timed.
    const double n = static_cast<double>(t.steps);
    const double g = static_cast<double>(t.gpu.steps);
    out_ << ',' << t.steps << ',';
    if (n > 0) out_ << t.wallMs / n;
    for (double v : {t.gpu.total(), t.gpu.constraints, t.gpu.p2g, t.gpu.grid, t.gpu.g2p, t.gpu.integrate}) {
        out_ << ',';
        if (g > 0) out_ << v / g;
    }
    out_ << '\n';
    out_.flush();
}

} // namespace mpm::io
