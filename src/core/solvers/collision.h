#pragma once

// Collider responses shared by all solvers. Both work on a velocity-like vector u (a
// velocity in m/s, or a displacement per step in m) and are homogeneous in u, so the same
// code serves force-based and position-based solvers.

#include "core/colliders.h"

namespace mpm {

// Lengths below this fraction of dx count as zero in the collision code.
inline constexpr float kRelativeEps = 1e-5f;

// Projects a grid node's u so the node does not move into a collider, with Coulomb friction
// on the tangential part. The node is tested at xi + lookahead * u (lookahead = dt for a
// velocity, 1 for a displacement). Sticky colliders are fixtures instead: nodes inside them
// get u = 0 (a clamped boundary), whatever their motion.
template <int D>
__device__ void collideGridNode(const Vec<D>& xi, Vec<D>& u, float lookahead, ColliderSet<D> colliders, float eps)
{
    for (int c = 0; c < colliders.count; ++c) {
        const Collider<D> obj = colliders.items[c];
        float phi;
        Vec<D> n;
        if (obj.sticky) {
            colliderDistance(obj, xi, eps, phi, n);
            if (phi <= 0.0f) u = Vec<D>();
            continue;
        }
        colliderDistance(obj, xi + u * lookahead, eps, phi, n);
        if (phi > 0.0f) continue;

        float un = u.dot(n);
        if (un >= 0.0f) continue;
        Vec<D> ut = u - n * un;
        float utLen = ut.length();
        if (utLen > eps) {
            float limit = obj.friction * -un;
            if (utLen <= limit)
                ut = Vec<D>();
            else
                ut -= ut / utLen * limit;
        }
        u = ut;
    }
}

// Moves a particle that ended up inside a collider back to the surface and removes the
// inward part of its u. Particles inside sticky colliders stay where they are.
template <int D>
__device__ void pushOutOfColliders(Vec<D>& x, Vec<D>& u, ColliderSet<D> colliders, float eps)
{
    for (int c = 0; c < colliders.count; ++c) {
        if (colliders.items[c].sticky) continue;
        float phi;
        Vec<D> n;
        colliderDistance(colliders.items[c], x, eps, phi, n);
        if (phi >= 0.0f) continue;
        x += n * -phi;
        float un = u.dot(n);
        if (un < 0.0f) {
            u -= n * un;
            u *= 0.95f;
        }
    }
}

} // namespace mpm
