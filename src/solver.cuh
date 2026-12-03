#pragma once
#include <cuda_runtime.h>

#include "particleSystem.h"
#include "grid.h"
#include "constants.h"
#include "boundary.h"

/// <summary>
/// Solve material constraints for each particle
/// </summary>
void solveConstraints(const ParticleSystem& ps);

/// <summary>
/// Particle to grid. Transfer particle mass, momentum, and force (computed using stresses) to grid nodes using interpolation functions.
/// </summary>
void p2g(const ParticleSystem& ps, Grid& grid);

/// <summary>
/// Update nodal velocities via time integration while enforcing boundary conditions.
/// </summary>
void updateGrid(Grid& grid, CollisionManagerDeviceData collisionData);

/// <summary>
/// Interpolate updated grid velocities back to particles.
/// </summary>
void g2p(ParticleSystem& ps, const Grid& grid);

/// <summary>
/// Update each particle's deformation gradient based on local velocity gradients and advect particle positions using updated velocities.
/// </summary>
void integrateParticle(ParticleSystem& ps, const Grid& grid, float dt, float gravity, CollisionManagerDeviceData collisionData);

/// <summary>
/// Init quadratic weights (grid step size is assumed to be 1.0)
/// </summary>
/// <param name="Xp">Particle position</param>
/// <param name="w">Returns the 3 stencil weights per dimension</param>
/// <param name="dw">Returns the 3 stencil weight derivatives per dimension</param>
/// <returns>Starting node index for the 3x3x3 stencil</returns>
__host__ __device__ inline Vector3f initQuadraticWeights(Vector3f Xp, Vector3f w[3], Vector3f dw[3])
{
    // Quadratic stencil base node starts at floor(Xp - 0.5f) in 3D
    Vector3f base_node(
        floorf(Xp.x - 0.5f),
        floorf(Xp.y - 0.5f),
        floorf(Xp.z - 0.5f)
    );

    // Offset from the base node center
    Vector3f offset = Xp - base_node;

    // B-spline distance offsets
    Vector3f d0 = Vector3f(1.5f, 1.5f, 1.5f) - offset;
    Vector3f d1 = offset - Vector3f(1.0f, 1.0f, 1.0f);
    Vector3f d2 = offset - Vector3f(0.5f, 0.5f, 0.5f);

    // Weights (x, y, z)
    w[0] = Vector3f(0.5f * d0.x * d0.x, 0.5f * d0.y * d0.y, 0.5f * d0.z * d0.z);
    w[1] = Vector3f(0.75f - d1.x * d1.x, 0.75f - d1.y * d1.y, 0.75f - d1.z * d1.z);
    w[2] = Vector3f(0.5f * d2.x * d2.x, 0.5f * d2.y * d2.y, 0.5f * d2.z * d2.z);

    // Gradients (x, y, z)
    dw[0] = offset - Vector3f(1.5f, 1.5f, 1.5f);
    dw[1] = (offset - Vector3f(1.0f, 1.0f, 1.0f)) * -2.0f;
    dw[2] = offset - Vector3f(0.5f, 0.5f, 0.5f);

    return base_node;
}