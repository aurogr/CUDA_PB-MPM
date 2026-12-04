#include "core/solvers/mls/mls.h"

#include "core/constitutive/elasticity.h"
#include "core/cudaCheck.h"
#include "core/solvers/collision.h"
#include "core/solvers/launch.h"

namespace mpm {
namespace {

// MLS-MPM momentum update: m_i v_i += w_ip (m_p C_p - dt V0 D^-1 tau_p) (x_i - x_p), with
// D^-1 = 4 / dx^2. Folding the stress term into the affine matrix (divided by m_p) lets the
// shared scatter transfer it.
template <int D>
__global__ void stressKernel(ParticleView<D> p, Mat<D>* affine, MaterialTable materials, float stressScale)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.count) return;
    const MaterialParams& mat = materials.entries[p.material[i]];
    const Mat<D> tau = kirchhoffStress(mat, p.F[i], p.Fp[i], p.J[i]);
    affine[i] = p.C[i] - tau * (stressScale * p.volume0[i] / p.mass[i]);
}

template <int D>
__global__ void integrateKernel(ParticleView<D> p, MaterialTable materials, ColliderSet<D> colliders, float dt,
                                float lo, Vec<D> hi, float dx)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.count) return;

    Vec<D> v = p.v[i];
    Vec<D> x = p.x[i] + v * dt;
    pushOutOfColliders(x, v, colliders, kRelativeEps * dx);
    // Keep the particle's stencil inside the grid.
    for (int a = 0; a < D; ++a) x[a] = fminf(fmaxf(x[a], lo), hi[a]);
    p.x[i] = x;
    p.v[i] = v;

    advanceMaterialState(materials.entries[p.material[i]], p.C[i] * dt, p.F[i], p.Fp[i], p.J[i]);
}

} // namespace

template <int D>
MlsSolver<D>::MlsSolver(const SimParams& params)
{
    // The grid carries velocities: one cell per step is the CFL limit.
    transfer_.initialize(params, params.dx / params.dt);
    affine_.allocate(params.maxParticles);
}

template <int D>
void MlsSolver<D>::step(Particles<D>& particles, const MaterialTable& materials, ColliderSet<D> colliders,
                        const SimParams& params)
{
    if (particles.count == 0) return;
    PhaseProfiler& profiler = this->profiler;
    const ParticleView<D> p = ParticleView<D>::of(particles);
    const int blocks = blocksFor(p.count);
    const float dt = params.dt;

    profiler.begin(params.profile);
    const float stressScale = dt * 4.0f / (params.dx * params.dx);
    stressKernel<D><<<blocks, kBlock>>>(p, affine_.data(), materials, stressScale);
    CUDA_CHECK_LAUNCH();
    profiler.mark(PhaseProfiler::Material);

    transfer_.scatter(p, p.v, affine_.data());
    profiler.mark(PhaseProfiler::P2G);

    Vec<D> gravityStep, hi;
    for (int a = 0; a < D; ++a) {
        gravityStep[a] = params.gravity[a] * dt;
        hi[a] = (params.cells[a] - 1.5f) * params.dx;
    }
    transfer_.updateNodes(colliders, gravityStep, dt);
    profiler.mark(PhaseProfiler::Grid);

    transfer_.gather(p, p.v, p.C);
    profiler.mark(PhaseProfiler::G2P);

    integrateKernel<D><<<blocks, kBlock>>>(p, materials, colliders, dt, 1.5f * params.dx, hi, params.dx);
    CUDA_CHECK_LAUNCH();
    profiler.mark(PhaseProfiler::Integrate);
    profiler.end();
}

template class MlsSolver<2>;
template class MlsSolver<3>;

} // namespace mpm
