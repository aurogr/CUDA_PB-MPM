#pragma once

// Simulation state on the device: particles (structure of arrays) and the background grid.

#include <cstdint>

#include "core/deviceBuffer.h"
#include "core/math.h"

namespace mpm {

// Canonical particle state shared by all solvers (docs/CONVENTIONS.md).
template <int D>
struct Particles {
    int count = 0;
    int capacity = 0;

    DeviceBuffer<Vec<D>> x;       // position (m)
    DeviceBuffer<Vec<D>> v;       // velocity (m/s)
    DeviceBuffer<Mat<D>> C;       // affine velocity field (1/s)
    DeviceBuffer<Mat<D>> F;       // elastic deformation gradient
    DeviceBuffer<Mat<D>> Fp;      // plastic deformation gradient (snow)
    DeviceBuffer<float> J;        // volume ratio (water)
    DeviceBuffer<float> mass;     // kg
    DeviceBuffer<float> volume0;  // initial volume
    DeviceBuffer<int32_t> material;
    // Creation index (0, 1, ... in the order particles were added). Sorting permutes the
    // arrays; id keeps track of which particle is which.
    DeviceBuffer<int32_t> id;

    void allocate(int cap)
    {
        capacity = cap;
        count = 0;
        x.allocate(cap);
        v.allocate(cap);
        C.allocate(cap);
        F.allocate(cap);
        Fp.allocate(cap);
        J.allocate(cap);
        mass.allocate(cap);
        volume0.allocate(cap);
        material.allocate(cap);
        id.allocate(cap);
    }
};

// Plain pointers to the particle arrays, passed to kernels.
template <int D>
struct ParticleView {
    int count;
    Vec<D>* x;
    Vec<D>* v;
    Mat<D>* C;
    Mat<D>* F;
    Mat<D>* Fp;
    float* J;
    const float* mass;
    const float* volume0;
    const int32_t* material;

    static ParticleView of(Particles<D>& p)
    {
        return {p.count, p.x.data(), p.v.data(), p.C.data(), p.F.data(), p.Fp.data(),
                p.J.data(), p.mass.data(), p.volume0.data(), p.material.data()};
    }
};

template <int D>
struct Grid {
    int nodes[D] = {};  // nodes per axis (cells + 1)
    int nodeCount = 0;
    float dx = 0.0f;

    DeviceBuffer<float> mass;
    // Mass-weighted vector per node. PB-MPM accumulates displacement momentum here and then
    // divides by mass to get the node displacement.
    DeviceBuffer<Vec<D>> momentum;

    void allocate(const int cells[], float spacing)
    {
        dx = spacing;
        nodeCount = 1;
        for (int i = 0; i < D; ++i) {
            nodes[i] = cells[i] + 1;
            nodeCount *= nodes[i];
        }
        mass.allocate(nodeCount);
        momentum.allocate(nodeCount);
    }

    void clear()
    {
        mass.zero();
        momentum.zero();
    }
};

template <int D>
struct GridView {
    int nodes[D];
    int nodeCount;
    float dx;
    float* mass;
    Vec<D>* momentum;

    static GridView of(Grid<D>& g)
    {
        GridView r{};
        for (int i = 0; i < D; ++i) r.nodes[i] = g.nodes[i];
        r.nodeCount = g.nodeCount;
        r.dx = g.dx;
        r.mass = g.mass.data();
        r.momentum = g.momentum.data();
        return r;
    }

    // Linear node index, x fastest.
    MPM_HD int index(const int c[D]) const
    {
        int idx = c[D - 1];
        for (int i = D - 2; i >= 0; --i) idx = idx * nodes[i] + c[i];
        return idx;
    }
    MPM_HD void coords(int idx, int c[D]) const
    {
        for (int i = 0; i < D; ++i) {
            c[i] = idx % nodes[i];
            idx /= nodes[i];
        }
    }
};

} // namespace mpm
