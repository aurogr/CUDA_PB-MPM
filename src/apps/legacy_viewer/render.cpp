#include "render.h"

#include <cuda_gl_interop.h>

#include <algorithm>
#include <cmath>

#include "core/cudaCheck.h"

namespace {

constexpr float kPi = 3.14159265f;

uint32_t rgba(int r, int g, int b) { return uint32_t(r) | uint32_t(g) << 8 | uint32_t(b) << 16 | 0xFFu << 24; }

mpm::MaterialPalette paletteFor(const mpm::Simulation& sim)
{
    mpm::MaterialPalette palette{};
    for (int i = 0; i < sim.materialCount(); ++i) {
        switch (sim.material(i).model) {
        case mpm::MaterialModel::Water: palette[i] = rgba(51, 153, 255); break;
        case mpm::MaterialModel::Snow: palette[i] = rgba(230, 230, 230); break;
        case mpm::MaterialModel::Elastic: palette[i] = rgba(204, 51, 51); break;
        case mpm::MaterialModel::FixedCorotated: palette[i] = rgba(230, 140, 40); break;
        case mpm::MaterialModel::NeoHookean: palette[i] = rgba(150, 90, 220); break;
        }
    }
    return palette;
}

void perspective(float fovyDeg, float aspect, float zNear, float zFar)
{
    float h = std::tan(fovyDeg / 360.0f * kPi) * zNear;
    glFrustum(-h * aspect, h * aspect, -h, h, zNear, zFar);
}

void lookAt(const float eye[3], const float center[3], const float up[3])
{
    float f[3] = {center[0] - eye[0], center[1] - eye[1], center[2] - eye[2]};
    float lf = std::sqrt(f[0] * f[0] + f[1] * f[1] + f[2] * f[2]);
    for (float& c : f) c /= lf;
    float s[3] = {f[1] * up[2] - f[2] * up[1], f[2] * up[0] - f[0] * up[2], f[0] * up[1] - f[1] * up[0]};
    float ls = std::sqrt(s[0] * s[0] + s[1] * s[1] + s[2] * s[2]);
    for (float& c : s) c /= ls;
    float u[3] = {s[1] * f[2] - s[2] * f[1], s[2] * f[0] - s[0] * f[2], s[0] * f[1] - s[1] * f[0]};
    float m[16] = {s[0], u[0], -f[0], 0, s[1], u[1], -f[1], 0, s[2], u[2], -f[2], 0, 0, 0, 0, 1};
    glMultMatrixf(m);
    glTranslatef(-eye[0], -eye[1], -eye[2]);
}

void wireBox(const float lo[3], const float hi[3])
{
    const float x[2] = {lo[0], hi[0]}, y[2] = {lo[1], hi[1]}, z[2] = {lo[2], hi[2]};
    glBegin(GL_LINES);
    for (int a = 0; a < 2; ++a)
        for (int b = 0; b < 2; ++b) {
            glVertex3f(x[0], y[a], z[b]);
            glVertex3f(x[1], y[a], z[b]);
            glVertex3f(x[a], y[0], z[b]);
            glVertex3f(x[a], y[1], z[b]);
            glVertex3f(x[a], y[b], z[0]);
            glVertex3f(x[a], y[b], z[1]);
        }
    glEnd();
}

} // namespace

GLRenderer::~GLRenderer() { release(); }

void GLRenderer::initialize(const mpm::Simulation& sim)
{
    glewInit();
    const mpm::SimParams& p = sim.params();
    dim_ = p.dim;
    dx_ = p.dx;
    for (int i = 0; i < 3; ++i) domain_[i] = (i < dim_ ? p.cells[i] : 0) * p.dx;
    capacity_ = sim.particleCapacity();

    if (dim_ == 3) {
        glEnable(GL_DEPTH_TEST);
        glDepthFunc(GL_LESS);
    }
    glEnable(GL_POINT_SMOOTH);
    glHint(GL_POINT_SMOOTH_HINT, GL_NICEST);
    glClearColor(0.1f, 0.1f, 0.1f, 1.0f);

    glGenBuffers(1, &positionVbo_);
    glBindBuffer(GL_ARRAY_BUFFER, positionVbo_);
    glBufferData(GL_ARRAY_BUFFER, capacity_ * 4 * sizeof(float), nullptr, GL_DYNAMIC_DRAW);
    glGenBuffers(1, &colorVbo_);
    glBindBuffer(GL_ARRAY_BUFFER, colorVbo_);
    glBufferData(GL_ARRAY_BUFFER, capacity_ * sizeof(uint32_t), nullptr, GL_DYNAMIC_DRAW);
    glBindBuffer(GL_ARRAY_BUFFER, 0);

    CUDA_CHECK(cudaGraphicsGLRegisterBuffer(&positionResource_, positionVbo_, cudaGraphicsMapFlagsWriteDiscard));
    CUDA_CHECK(cudaGraphicsGLRegisterBuffer(&colorResource_, colorVbo_, cudaGraphicsMapFlagsWriteDiscard));
}

void GLRenderer::resize(int width, int height)
{
    width_ = std::max(width, 1);
    height_ = std::max(height, 1);
    glViewport(0, 0, width_, height_);
}

void GLRenderer::setCamera()
{
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    if (dim_ == 2) {
        glOrtho(0, domain_[0], 0, domain_[1], -1, 1);
        glMatrixMode(GL_MODELVIEW);
        glLoadIdentity();
        return;
    }
    const float maxDim = std::max({domain_[0], domain_[1], domain_[2]});
    perspective(45.0f, float(width_) / float(height_), 0.01f * maxDim, 20.0f * maxDim);
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
    const float center[3] = {0.5f * domain_[0], 0.5f * domain_[1], 0.5f * domain_[2]};
    const float eye[3] = {center[0] + maxDim, center[1] + maxDim, center[2] + maxDim};
    const float up[3] = {0, 1, 0};
    lookAt(eye, center, up);
}

void GLRenderer::render(const mpm::Simulation& sim)
{
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    setCamera();
    drawDomain();
    drawColliders(sim);
    drawParticles(sim);
}

void GLRenderer::drawDomain()
{
    if (dim_ == 2) {
        // Background grid, one line per cell.
        glColor3f(0.2f, 0.2f, 0.2f);
        glLineWidth(1.0f);
        glBegin(GL_LINES);
        for (float x = 0.0f; x <= domain_[0] + 0.5f * dx_; x += dx_) {
            glVertex2f(x, 0.0f);
            glVertex2f(x, domain_[1]);
        }
        for (float y = 0.0f; y <= domain_[1] + 0.5f * dx_; y += dx_) {
            glVertex2f(0.0f, y);
            glVertex2f(domain_[0], y);
        }
        glEnd();
        return;
    }
    // Inner faces of the 2-cell-thick walls.
    glColor3f(0.3f, 0.3f, 0.3f);
    const float pad = 2.0f * dx_;
    const float lo[3] = {pad, pad, pad};
    const float hi[3] = {domain_[0] - pad, domain_[1] - pad, domain_[2] - pad};
    wireBox(lo, hi);
}

void GLRenderer::drawColliders(const mpm::Simulation& sim)
{
    using Shape = mpm::ColliderDesc::Shape;
    for (const mpm::ColliderDesc& c : sim.colliders()) {
        if (dim_ == 2) {
            glColor3f(0.5f, 0.0f, 0.0f);
            if (c.shape == Shape::Box) {
                glPushMatrix();
                glTranslatef(c.center[0], c.center[1], 0.0f);
                glRotatef(c.rotation[2] * 180.0f / kPi, 0, 0, 1);
                glBegin(GL_QUADS);
                glVertex2f(-c.halfExtents[0], -c.halfExtents[1]);
                glVertex2f(c.halfExtents[0], -c.halfExtents[1]);
                glVertex2f(c.halfExtents[0], c.halfExtents[1]);
                glVertex2f(-c.halfExtents[0], c.halfExtents[1]);
                glEnd();
                glPopMatrix();
            } else {
                glBegin(GL_TRIANGLE_FAN);
                glVertex2f(c.center[0], c.center[1]);
                for (int i = 0; i <= 32; ++i) {
                    float t = 2.0f * kPi * i / 32.0f;
                    glVertex2f(c.center[0] + c.radius * std::cos(t), c.center[1] + c.radius * std::sin(t));
                }
                glEnd();
            }
            continue;
        }

        if (c.isBoundary) continue;
        glColor3f(0.5f, 0.1f, 0.1f);
        glPushMatrix();
        glTranslatef(c.center[0], c.center[1], c.center[2]);
        if (c.shape == Shape::Box) {
            // R = Rz * Ry * Rx
            glRotatef(c.rotation[2] * 180.0f / kPi, 0, 0, 1);
            glRotatef(c.rotation[1] * 180.0f / kPi, 0, 1, 0);
            glRotatef(c.rotation[0] * 180.0f / kPi, 1, 0, 0);
            const float lo[3] = {-c.halfExtents[0], -c.halfExtents[1], -c.halfExtents[2]};
            wireBox(lo, c.halfExtents.data());
        } else {
            const int stacks = 10, sectors = 16;
            const float r = c.radius;
            for (int i = 1; i < stacks; ++i) {
                float phi = kPi * i / stacks;
                glBegin(GL_LINE_LOOP);
                for (int j = 0; j < sectors; ++j) {
                    float t = 2.0f * kPi * j / sectors;
                    glVertex3f(r * std::sin(phi) * std::cos(t), r * std::cos(phi), r * std::sin(phi) * std::sin(t));
                }
                glEnd();
            }
            for (int j = 0; j < sectors; ++j) {
                float t = 2.0f * kPi * j / sectors;
                glBegin(GL_LINE_STRIP);
                for (int i = 0; i <= stacks; ++i) {
                    float phi = kPi * i / stacks;
                    glVertex3f(r * std::sin(phi) * std::cos(t), r * std::cos(phi), r * std::sin(phi) * std::sin(t));
                }
                glEnd();
            }
        }
        glPopMatrix();
    }
}

void GLRenderer::drawParticles(const mpm::Simulation& sim)
{
    cudaGraphicsResource_t resources[2] = {positionResource_, colorResource_};
    CUDA_CHECK(cudaGraphicsMapResources(2, resources, 0));
    float* positions = nullptr;
    uint32_t* colors = nullptr;
    size_t bytes = 0;
    CUDA_CHECK(cudaGraphicsResourceGetMappedPointer(reinterpret_cast<void**>(&positions), &bytes, positionResource_));
    CUDA_CHECK(cudaGraphicsResourceGetMappedPointer(reinterpret_cast<void**>(&colors), &bytes, colorResource_));
    const int count = sim.writeRenderPoints(positions, colors, paletteFor(sim));
    CUDA_CHECK(cudaGraphicsUnmapResources(2, resources, 0));
    if (count == 0) return;

    glEnableClientState(GL_VERTEX_ARRAY);
    glEnableClientState(GL_COLOR_ARRAY);
    glBindBuffer(GL_ARRAY_BUFFER, positionVbo_);
    glVertexPointer(3, GL_FLOAT, 4 * sizeof(float), nullptr);
    glBindBuffer(GL_ARRAY_BUFFER, colorVbo_);
    glColorPointer(4, GL_UNSIGNED_BYTE, 0, nullptr);
    glPointSize(dim_ == 2 ? 3.0f : 3.5f);
    glDrawArrays(GL_POINTS, 0, count);
    glDisableClientState(GL_COLOR_ARRAY);
    glDisableClientState(GL_VERTEX_ARRAY);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
}

void GLRenderer::release()
{
    if (positionResource_) {
        CUDA_CHECK(cudaGraphicsUnregisterResource(positionResource_));
        positionResource_ = nullptr;
    }
    if (colorResource_) {
        CUDA_CHECK(cudaGraphicsUnregisterResource(colorResource_));
        colorResource_ = nullptr;
    }
    if (positionVbo_) glDeleteBuffers(1, &positionVbo_);
    if (colorVbo_) glDeleteBuffers(1, &colorVbo_);
    positionVbo_ = colorVbo_ = 0;
}
