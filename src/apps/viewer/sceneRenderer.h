#pragma once

// Draws a simulation: particles as camera-facing discs (shaded as spheres in 3D) read from
// buffers that CUDA fills each frame, and the domain and colliders as lines.

#include <array>
#include <cstdint>

#include "camera.h"
#include "core/simulation.h"
#include "interop.h"
#include "vulkanContext.h"

namespace viewer {

enum class ColorMode : int { Material = 0, Sequential = 1, Diverging = 2 };

// Matches the std140 block in shaders/common.glsl.
struct Uniforms {
    Mat4 viewProj{};
    float right[4] = {};
    float up[4] = {};
    float params[4] = {}; // radius, colour mode, shaded, unused
    float range[4] = {};  // sequential: (lo, hi); diverging: (centre, half span)
    uint32_t palette[16] = {};
};
static_assert(sizeof(Uniforms) == 192, "Uniforms must match the std140 layout");

class SceneRenderer {
public:
    SceneRenderer() = default;
    SceneRenderer(const SceneRenderer&) = delete;
    SceneRenderer& operator=(const SceneRenderer&) = delete;
    ~SceneRenderer() { destroy(); }

    void create(VulkanContext& context);
    void destroy();

    // Sizes the particle buffers for the simulation's capacity and builds the line geometry
    // (domain outline, colliders). Waits for the device to be idle.
    void setScene(const mpm::Simulation& sim);

    // Writes the particles into frame slot `frame` with CUDA and waits for the copy (and the
    // simulation steps queued before it) to finish. Call after the slot's fence was waited on.
    int uploadParticles(int frame, const mpm::Simulation& sim, mpm::RenderScalar scalar);

    void draw(VkCommandBuffer cmd, int frame, const Uniforms& uniforms, int particleCount, bool drawLines);

private:
    struct LineVertex {
        float x, y, z;
        uint32_t rgba;
    };
    struct FrameResources {
        SharedBuffer positions; // float4 per particle
        SharedBuffer materials; // int32 per particle
        VkBuffer uniform = VK_NULL_HANDLE;
        VkDeviceMemory uniformMemory = VK_NULL_HANDLE;
        void* uniformMapped = nullptr;
        VkDescriptorSet set = VK_NULL_HANDLE;
    };

    VkPipeline createPipeline(const uint32_t* vertCode, size_t vertBytes, const uint32_t* fragCode, size_t fragBytes,
                              bool lines);
    void createHostBuffer(VkDeviceSize bytes, VkBufferUsageFlags usage, VkBuffer& buffer, VkDeviceMemory& memory,
                          void** mapped);
    void writeDescriptors(FrameResources& frame);

    VulkanContext* context_ = nullptr;
    VkDescriptorSetLayout setLayout_ = VK_NULL_HANDLE;
    VkPipelineLayout pipelineLayout_ = VK_NULL_HANDLE;
    VkPipeline particlePipeline_ = VK_NULL_HANDLE;
    VkPipeline linePipeline_ = VK_NULL_HANDLE;
    VkDescriptorPool descriptorPool_ = VK_NULL_HANDLE;
    std::array<FrameResources, kFramesInFlight> frames_;
    int capacity_ = 0;

    VkBuffer lineBuffer_ = VK_NULL_HANDLE;
    VkDeviceMemory lineMemory_ = VK_NULL_HANDLE;
    uint32_t lineVertexCount_ = 0;
};

} // namespace viewer
