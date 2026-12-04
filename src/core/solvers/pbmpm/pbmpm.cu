#include "core/solvers/pbmpm/pbmpm.h"

#include "core/cudaCheck.h"
#include "core/solvers/collision.h"
#include "core/solvers/launch.h"
#include "core/solvers/pbmpm/constraints.h"

namespace mpm {
namespace {

template <int D>
__global__ void beginStepKernel(ParticleView<D> p, Vec<D>* delta, Mat<D>* dgrad, float dt)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.count) return;
    delta[i] = p.v[i] * dt;
    dgrad[i] = p.C[i] * dt;
}

template <int D>
__global__ void projectConstraintsKernel(ParticleView<D> p, Mat<D>* dgrad, MaterialTable materials)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.count) return;
    Mat<D> d = dgrad[i];
    pbmpm::project(materials.entries[p.material[i]], p.F[i], p.Fp[i], p.J[i], d);
    dgrad[i] = d;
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
    pbmpm::advanceState(materials.entries[p.material[i]], dg, p.F[i], p.Fp[i], p.J[i]);

    const float invDt = 1.0f / dt;
    p.v[i] = d * invDt;
    p.C[i] = dg * invDt;
}

} // namespace

template <int D>
PbmpmSolver<D>::PbmpmSolver(const SimParams& params)
{
    // The grid carries displacements per step: about one cell at most.
    transfer_.initialize(params, params.dx);
    delta_.allocate(params.maxParticles);
    dgrad_.allocate(params.maxParticles);
}

template <int D>
void PbmpmSolver<D>::step(Particles<D>& particles, const MaterialTable& materials, ColliderSet<D> colliders,
                          const SimParams& params)
{
    if (particles.count == 0) return;
    PhaseProfiler& profiler = this->profiler;
    const ParticleView<D> p = ParticleView<D>::of(particles);
    const int blocks = blocksFor(p.count);

    profiler.begin(params.profile);
    beginStepKernel<D><<<blocks, kBlock>>>(p, delta_.data(), dgrad_.data(), params.dt);
    CUDA_CHECK_LAUNCH();
    profiler.mark(PhaseProfiler::Integrate);

    for (int it = 0; it < params.solverIterations; ++it) {
        projectConstraintsKernel<D><<<blocks, kBlock>>>(p, dgrad_.data(), materials);
        CUDA_CHECK_LAUNCH();
        profiler.mark(PhaseProfiler::Material);
        transfer_.scatter(p, delta_.data(), dgrad_.data());
        profiler.mark(PhaseProfiler::P2G);
        // Gravity is not a grid force here: it enters the next step's displacement.
        transfer_.updateNodes(colliders, Vec<D>(), 1.0f);
        profiler.mark(PhaseProfiler::Grid);
        transfer_.gather(p, delta_.data(), dgrad_.data());
        profiler.mark(PhaseProfiler::G2P);
    }

    Vec<D> gravityStep, hi;
    const float dt2 = params.dt * params.dt;
    // The 1.5-cell margin keeps the quadratic stencil inside the grid.
    const float lo = 1.5f * params.dx;
    for (int a = 0; a < D; ++a) {
        gravityStep[a] = params.gravity[a] * dt2;
        hi[a] = (params.cells[a] - 1.5f) * params.dx;
    }
    integrateKernel<D><<<blocks, kBlock>>>(p, delta_.data(), dgrad_.data(), materials, colliders, gravityStep,
                                           params.dt, lo, hi, params.dx);
    CUDA_CHECK_LAUNCH();
    profiler.mark(PhaseProfiler::Integrate);
    profiler.end();
}

template class PbmpmSolver<2>;
template class PbmpmSolver<3>;

} // namespace mpm
