#pragma once

// Device-side colliders: signed distance and outward normal for spheres and (optionally
// rotated) boxes. Positions are in metres.

#include "core/math.h"

namespace mpm {

template <int D>
struct Collider {
    int shape; // 0 = sphere, 1 = box (ColliderDesc::Shape)
    Vec<D> center;
    Vec<D> half; // box half extents; spheres store the radius in half[0]
    float rotation;
    float friction;
};

template <int D>
struct ColliderSet {
    const Collider<D>* items = nullptr;
    int count = 0;
};

namespace detail {

// Box rotations act in the x-y plane in 2D and about the y axis (x-z plane) in 3D.
template <int D>
MPM_HD Vec<D> rotatePlane(Vec<D> v, float angle)
{
    constexpr int a = 0;
    constexpr int b = D == 2 ? 1 : 2;
    float c = cosf(angle), s = sinf(angle);
    float va = c * v[a] - s * v[b];
    float vb = s * v[a] + c * v[b];
    v[a] = va;
    v[b] = vb;
    return v;
}

} // namespace detail

// Signed distance phi (negative inside) and outward unit normal n at pos.
// eps is the length below which a direction is considered degenerate.
template <int D>
MPM_HD void colliderDistance(const Collider<D>& obj, const Vec<D>& pos, float eps, float& phi, Vec<D>& n)
{
    if (obj.shape == 0) {
        Vec<D> r = pos - obj.center;
        float dist = r.length();
        phi = dist - obj.half[0];
        if (dist > eps) {
            n = r / dist;
        } else {
            n = Vec<D>();
            n[1] = 1.0f;
        }
        return;
    }

    Vec<D> local = pos - obj.center;
    if (obj.rotation != 0.0f) local = detail::rotatePlane(local, -obj.rotation);

    Vec<D> q, sign;
    float outsideSq = 0.0f;
    float maxQ = -1e30f;
    int maxAxis = 0;
    for (int i = 0; i < D; ++i) {
        q[i] = fabsf(local[i]) - obj.half[i];
        sign[i] = local[i] < 0.0f ? -1.0f : 1.0f;
        float qo = fmaxf(q[i], 0.0f);
        outsideSq += qo * qo;
        if (q[i] > maxQ) {
            maxQ = q[i];
            maxAxis = i;
        }
    }
    float outside = sqrtf(outsideSq);
    phi = outside + fminf(maxQ, 0.0f);

    n = Vec<D>();
    if (outside > 0.0f) {
        for (int i = 0; i < D; ++i) n[i] = q[i] > 0.0f ? sign[i] * q[i] / outside : 0.0f;
    } else {
        n[maxAxis] = sign[maxAxis];
    }
    if (obj.rotation != 0.0f) n = detail::rotatePlane(n, obj.rotation);
}

} // namespace mpm
