#pragma once

#include <GL/glew.h>

#include <cuda_runtime.h>

#include "core/simulation.h"

// Fixed-function OpenGL renderer for the legacy viewer. Particle data goes from CUDA to
// the vertex buffers through CUDA-GL interop, without a host round trip.
class GLRenderer {
public:
    GLRenderer() = default;
    ~GLRenderer();
    GLRenderer(const GLRenderer&) = delete;
    GLRenderer& operator=(const GLRenderer&) = delete;

    void initialize(const mpm::Simulation& sim);
    void resize(int width, int height);
    void render(const mpm::Simulation& sim);
    void release();

private:
    void setCamera();
    void drawDomain();
    void drawColliders(const mpm::Simulation& sim);
    void drawParticles(const mpm::Simulation& sim);

    int dim_ = 3;
    float domain_[3] = {};
    float dx_ = 1.0f;
    int width_ = 1;
    int height_ = 1;
    int capacity_ = 0;
    GLuint positionVbo_ = 0;
    GLuint colorVbo_ = 0;
    cudaGraphicsResource_t positionResource_ = nullptr;
    cudaGraphicsResource_t colorResource_ = nullptr;
};
