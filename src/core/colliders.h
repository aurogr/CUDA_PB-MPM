#pragma once

// Device-side colliders: signed distance and outward normal for spheres and (optionally
// rotated) boxes. Positions are in metres.

#include "core/math.h"

namespace mpm {

template <int D>
struct Collider {
    int shape; // 0 = sphere, 1 = box (ColliderDesc::Shape)
    Vec<D> center;
    Vec<D> half;     // box half extents; spheres store the radius in half[0]
    Mat<D> rotation; // box orientation: local-to-world rotation
    int rotated;     // 0 when rotation is the identity
    float friction;
    int sticky; // 1: a fixture that holds the grid nodes inside it still (see collision.h)
};

template <int D>
struct ColliderSet {
    const Collider<D>* items = nullptr;
    int count = 0;
};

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
    if (obj.rotated) local = obj.rotation.transpose() * local;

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
    if (obj.rotated) n = obj.rotation * n;
}

} // namespace mpm
