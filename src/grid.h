#pragma once
#include <cuda_runtime.h>

#include "constants.h"
#include "cudaCheck.h"
#include "types.h"

class Grid {
public:
    int grid_x = 0;
    int grid_y = 0;
    int grid_z = 0;
    int num_nodes = 0;
    // grid spacing is going to be 1 for simplicity

    // --- GPU Device Pointers ---
    float* d_Mi = nullptr; // Node mass
    Vector3f* d_Di = nullptr; // Displacement momemtum

    void initialize(int x, int y, int z) {
        grid_x = x;
        grid_y = y;
        grid_z = z;
        num_nodes = (grid_x + 1) * (grid_y + 1) * (grid_z + 1);

        CUDA_CHECK(cudaMalloc(&d_Mi, num_nodes * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_Di, num_nodes * sizeof(Vector3f)));

        clear();
    }

    void clear() {
        CUDA_CHECK(cudaMemset(d_Mi, 0, num_nodes * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_Di, 0, num_nodes * sizeof(Vector3f)));
    }

    void free() {
        cudaFreeAndReset(d_Mi);
        cudaFreeAndReset(d_Di);
    }
};