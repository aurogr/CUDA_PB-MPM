#include "io/metrics.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "core/constitutive/elasticity.h"

namespace mpm::io {
namespace {

template <int D>
Mat<D> toMat(const std::array<float, 9>& a)
{
    Mat<D> m;
    for (int i = 0; i < D; ++i)
        for (int j = 0; j < D; ++j) m(i, j) = a[i * 3 + j];
    return m;
}

template <int D>
double elasticEnergy(const ParticleSnapshot& s, const std::vector<MaterialParams>& materials)
{
    double sum = 0.0;
    for (size_t i = 0; i < s.x.size(); ++i) {
        const MaterialParams& mat = materials[s.material[i]];
        const double volume0 = s.mass[i] / mat.density;
        const Mat<D> fp = s.Fp.empty() ? Mat<D>::identity() : toMat<D>(s.Fp[i]);
        sum += volume0 * elasticEnergyDensity(mat, toMat<D>(s.F[i]), fp, s.J[i]);
    }
    return sum;
}

} // namespace

std::vector<float> volumeRatios(const ParticleSnapshot& s, int dim, const std::vector<MaterialParams>& materials)
{
    std::vector<float> j(s.x.size(), 1.0f);
    if (s.F.size() != s.x.size()) return j;
    for (size_t i = 0; i < s.x.size(); ++i) {
        const int mat = s.material[i];
        if (mat >= 0 && mat < static_cast<int>(materials.size()) && materials[mat].model == MaterialModel::Water &&
            !s.J.empty()) {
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

Metrics computeMetrics(const ParticleSnapshot& s, const SimParams& params, const std::vector<MaterialParams>& materials,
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
        std::vector<float> j = volumeRatios(s, params.dim, materials);
        m.jMin = inf;
        m.jMax = -inf;
        double sum = 0.0;
        for (float v : j) {
            m.jMin = std::min(m.jMin, double(v));
            m.jMax = std::max(m.jMax, double(v));
            sum += v;
        }
        m.jMean = sum / j.size();

        bool energyBased = params.solver != SolverType::Pbmpm && s.J.size() == s.x.size();
        for (int32_t id : s.material)
            energyBased = energyBased && id >= 0 && id < static_cast<int>(materials.size()) &&
                          hasElasticEnergy(materials[id].model);
        if (energyBased)
            m.elasticEnergy = params.dim == 2 ? elasticEnergy<2>(s, materials) : elasticEnergy<3>(s, materials);
    }
    return m;
}

std::array<double, 3> meanPosition(const ParticleSnapshot& s, const std::vector<int>& indices)
{
    std::array<double, 3> sum{};
    for (int i : indices)
        for (int a = 0; a < 3; ++a) sum[a] += s.x[i][a];
    if (!indices.empty())
        for (double& v : sum) v /= static_cast<double>(indices.size());
    return sum;
}

bool isFinite(const Metrics& m)
{
    double sum = m.kineticEnergy + m.potentialEnergy + m.jMin + m.jMax;
    for (int a = 0; a < 3; ++a) sum += m.momentum[a] + m.centerOfMass[a];
    if (!std::isnan(m.elasticEnergy)) sum += m.elasticEnergy;
    return std::isfinite(sum);
}

MetricsWriter::MetricsWriter(const std::string& path, const std::vector<std::string>& probeNames) : out_(path)
{
    if (!out_) throw std::runtime_error("cannot write " + path);
    out_.precision(9);
    out_ << "time,step,particles,kinetic_energy,potential_energy,elastic_energy,total_energy,"
            "momentum_x,momentum_y,momentum_z,angular_momentum_x,angular_momentum_y,angular_momentum_z,"
            "com_x,com_y,com_z,min_x,min_y,min_z,max_x,max_y,max_z,j_min,j_mean,j_max,"
            "interval_steps,wall_ms_per_step,gpu_ms_per_step,material_ms,p2g_ms,grid_ms,g2p_ms,integrate_ms";
    for (const std::string& name : probeNames)
        out_ << ",probe_" << name << "_x,probe_" << name << "_y,probe_" << name << "_z";
    out_ << '\n';
}

void MetricsWriter::write(const Metrics& m, const IntervalTiming& t)
{
    // Total energy includes the elastic energy where it is defined (empty column otherwise).
    const bool hasElastic = !std::isnan(m.elasticEnergy);
    out_ << m.time << ',' << m.step << ',' << m.particles << ',' << m.kineticEnergy << ',' << m.potentialEnergy << ',';
    if (hasElastic) out_ << m.elasticEnergy;
    out_ << ',' << m.kineticEnergy + m.potentialEnergy + (hasElastic ? m.elasticEnergy : 0.0);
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
    for (double v : {t.gpu.total(), t.gpu.material, t.gpu.p2g, t.gpu.grid, t.gpu.g2p, t.gpu.integrate}) {
        out_ << ',';
        if (g > 0) out_ << v / g;
    }
    for (const auto& p : m.probes) out_ << ',' << p[0] << ',' << p[1] << ',' << p[2];
    out_ << '\n';
    out_.flush();
}

} // namespace mpm::io
