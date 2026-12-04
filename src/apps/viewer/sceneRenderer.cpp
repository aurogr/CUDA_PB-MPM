#include "sceneRenderer.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "core/cudaCheck.h"

// SPIR-V generated at build time by glslang (see CMakeLists.txt).
#include "shaders/lines.frag.h"
#include "shaders/lines.vert.h"
#include "shaders/particles.frag.h"
#include "shaders/particles.vert.h"

namespace viewer {
namespace {

constexpr float kPi = 3.14159265f;

constexpr uint32_t rgba(int r, int g, int b) { return uint32_t(r) | uint32_t(g) << 8 | uint32_t(b) << 16 | 0xFFu << 24; }

constexpr uint32_t kDomainColor = rgba(110, 110, 110);
constexpr uint32_t kWallColor = rgba(80, 80, 80);
constexpr uint32_t kColliderColor = rgba(200, 120, 110);
constexpr uint32_t kFixtureColor = rgba(120, 170, 220); // sticky colliders (clamps)

// Rotates a local point by R = Rz * Ry * Rx and translates it.
Vec3 place(const mpm::ColliderDesc& c, Vec3 p)
{
    const float cx = std::cos(c.rotation[0]), sx = std::sin(c.rotation[0]);
    const float cy = std::cos(c.rotation[1]), sy = std::sin(c.rotation[1]);
    const float cz = std::cos(c.rotation[2]), sz = std::sin(c.rotation[2]);
    p = {p[0], cx * p[1] - sx * p[2], sx * p[1] + cx * p[2]};
    p = {cy * p[0] + sy * p[2], p[1], -sy * p[0] + cy * p[2]};
    p = {cz * p[0] - sz * p[1], sz * p[0] + cz * p[1], p[2]};
    return {p[0] + c.center[0], p[1] + c.center[1], p[2] + c.center[2]};
}

// Same layout as SceneRenderer::LineVertex.
struct Vertex {
    float x, y, z;
    uint32_t rgba;
};

class LineBuilder {
public:
    void segment(const Vec3& a, const Vec3& b, uint32_t color)
    {
        vertices.push_back({a[0], a[1], a[2], color});
        vertices.push_back({b[0], b[1], b[2], color});
    }

    // Box with corners lo/hi in local coordinates, placed by `transform`.
    template <typename Transform>
    void box(const Vec3& lo, const Vec3& hi, bool flat, uint32_t color, Transform transform)
    {
        auto corner = [&](int i) {
            return transform(Vec3{i & 1 ? hi[0] : lo[0], i & 2 ? hi[1] : lo[1], i & 4 ? hi[2] : lo[2]});
        };
        for (int i = 0; i < 8; ++i)
            for (int axis = 0; axis < 3; ++axis) {
                const int j = i | (1 << axis);
                if (j == i || (flat && (axis == 2 || (i & 4)))) continue;
                segment(corner(i), corner(j), color);
            }
    }

    // Circle of radius r around the origin in the plane spanned by axes a and b, placed by `transform`.
    template <typename Transform>
    void circle(float r, int a, int b, uint32_t color, Transform transform)
    {
        const int n = 48;
        for (int i = 0; i < n; ++i) {
            Vec3 p{}, q{};
            p[a] = r * std::cos(2 * kPi * i / n);
            p[b] = r * std::sin(2 * kPi * i / n);
            q[a] = r * std::cos(2 * kPi * (i + 1) / n);
            q[b] = r * std::sin(2 * kPi * (i + 1) / n);
            segment(transform(p), transform(q), color);
        }
    }

    std::vector<Vertex> vertices;
};

std::vector<uint8_t> buildLines(const mpm::Simulation& sim, uint32_t& vertexCount)
{
    const mpm::SimParams& p = sim.params();
    const bool flat = p.dim == 2;
    const auto identity = [](const Vec3& v) { return v; };
    LineBuilder lines;
    const Vec3 domain = {p.cells[0] * p.dx, p.cells[1] * p.dx, flat ? 0.0f : p.cells[2] * p.dx};
    lines.box({0, 0, 0}, domain, flat, kDomainColor, identity);

    using Shape = mpm::ColliderDesc::Shape;
    for (const mpm::ColliderDesc& c : sim.colliders()) {
        // In 3D the domain walls would hide the scene; in 2D their outlines show where the
        // fluid can go.
        if (c.isBoundary && !flat) continue;
        const uint32_t color = c.isBoundary ? kWallColor : c.sticky ? kFixtureColor : kColliderColor;
        const auto transform = [&](const Vec3& v) { return place(c, v); };
        if (c.shape == Shape::Box) {
            const Vec3 h = {c.halfExtents[0], c.halfExtents[1], flat ? 0.0f : c.halfExtents[2]};
            lines.box({-h[0], -h[1], -h[2]}, h, flat, color, transform);
        } else {
            lines.circle(c.radius, 0, 1, color, transform);
            if (!flat) {
                lines.circle(c.radius, 1, 2, color, transform);
                lines.circle(c.radius, 0, 2, color, transform);
            }
        }
    }
    vertexCount = static_cast<uint32_t>(lines.vertices.size());
    std::vector<uint8_t> bytes(lines.vertices.size() * sizeof(lines.vertices[0]));
    std::memcpy(bytes.data(), lines.vertices.data(), bytes.size());
    return bytes;
}

VkShaderModule shaderModule(VkDevice device, const uint32_t* code, size_t bytes)
{
    VkShaderModuleCreateInfo info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    info.codeSize = bytes;
    info.pCode = code;
    VkShaderModule module;
    VK_CHECK(vkCreateShaderModule(device, &info, nullptr, &module));
    return module;
}

} // namespace

void SceneRenderer::create(VulkanContext& context)
{
    context_ = &context;
    const VkDevice device = context.device;

    VkDescriptorSetLayoutBinding bindings[3] = {};
    bindings[0] = {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                   nullptr};
    bindings[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr};
    bindings[2] = {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    layoutInfo.bindingCount = 3;
    layoutInfo.pBindings = bindings;
    VK_CHECK(vkCreateDescriptorSetLayout(device, &layoutInfo, nullptr, &setLayout_));

    VkPipelineLayoutCreateInfo pipelineLayout{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pipelineLayout.setLayoutCount = 1;
    pipelineLayout.pSetLayouts = &setLayout_;
    VK_CHECK(vkCreatePipelineLayout(device, &pipelineLayout, nullptr, &pipelineLayout_));

    particlePipeline_ = createPipeline(kParticlesVert, sizeof(kParticlesVert), kParticlesFrag, sizeof(kParticlesFrag), false);
    linePipeline_ = createPipeline(kLinesVert, sizeof(kLinesVert), kLinesFrag, sizeof(kLinesFrag), true);

    VkDescriptorPoolSize sizes[2] = {{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, kFramesInFlight},
                                     {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2 * kFramesInFlight}};
    VkDescriptorPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    poolInfo.maxSets = kFramesInFlight;
    poolInfo.poolSizeCount = 2;
    poolInfo.pPoolSizes = sizes;
    VK_CHECK(vkCreateDescriptorPool(device, &poolInfo, nullptr, &descriptorPool_));

    for (FrameResources& f : frames_) {
        createHostBuffer(sizeof(Uniforms), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, f.uniform, f.uniformMemory,
                         &f.uniformMapped);
        VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        alloc.descriptorPool = descriptorPool_;
        alloc.descriptorSetCount = 1;
        alloc.pSetLayouts = &setLayout_;
        VK_CHECK(vkAllocateDescriptorSets(device, &alloc, &f.set));
    }
}

VkPipeline SceneRenderer::createPipeline(const uint32_t* vertCode, size_t vertBytes, const uint32_t* fragCode,
                                         size_t fragBytes, bool lines)
{
    const VkDevice device = context_->device;
    VkShaderModule vert = shaderModule(device, vertCode, vertBytes);
    VkShaderModule frag = shaderModule(device, fragCode, fragBytes);
    VkPipelineShaderStageCreateInfo stages[2] = {};
    stages[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vert, "main",
                 nullptr};
    stages[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, frag,
                 "main", nullptr};

    // Particles pull their data from storage buffers; lines use a vertex buffer.
    VkVertexInputBindingDescription binding{0, sizeof(LineVertex), VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription attributes[2] = {
        {0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(LineVertex, x)},
        {1, 0, VK_FORMAT_R8G8B8A8_UNORM, offsetof(LineVertex, rgba)},
    };
    VkPipelineVertexInputStateCreateInfo vertexInput{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    if (lines) {
        vertexInput.vertexBindingDescriptionCount = 1;
        vertexInput.pVertexBindingDescriptions = &binding;
        vertexInput.vertexAttributeDescriptionCount = 2;
        vertexInput.pVertexAttributeDescriptions = attributes;
    }
    VkPipelineInputAssemblyStateCreateInfo assembly{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    assembly.topology = lines ? VK_PRIMITIVE_TOPOLOGY_LINE_LIST : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;

    VkPipelineViewportStateCreateInfo viewport{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    viewport.viewportCount = 1;
    viewport.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo raster{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    raster.polygonMode = VK_POLYGON_MODE_FILL;
    raster.cullMode = VK_CULL_MODE_NONE;
    raster.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo multisample{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo depth{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    depth.depthTestEnable = VK_TRUE;
    depth.depthWriteEnable = VK_TRUE;
    depth.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL; // 2D draws everything at one depth
    VkPipelineColorBlendAttachmentState blendAttachment{};
    blendAttachment.colorWriteMask =
        VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    VkPipelineColorBlendStateCreateInfo blend{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    blend.attachmentCount = 1;
    blend.pAttachments = &blendAttachment;
    const VkDynamicState dynamicStates[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dynamic.dynamicStateCount = 2;
    dynamic.pDynamicStates = dynamicStates;

    VkPipelineRenderingCreateInfo rendering{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    rendering.colorAttachmentCount = 1;
    rendering.pColorAttachmentFormats = &context_->colorFormat;
    rendering.depthAttachmentFormat = context_->depthFormat;

    VkGraphicsPipelineCreateInfo info{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    info.pNext = &rendering;
    info.stageCount = 2;
    info.pStages = stages;
    info.pVertexInputState = &vertexInput;
    info.pInputAssemblyState = &assembly;
    info.pViewportState = &viewport;
    info.pRasterizationState = &raster;
    info.pMultisampleState = &multisample;
    info.pDepthStencilState = &depth;
    info.pColorBlendState = &blend;
    info.pDynamicState = &dynamic;
    info.layout = pipelineLayout_;
    VkPipeline pipeline;
    VK_CHECK(vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &info, nullptr, &pipeline));
    vkDestroyShaderModule(device, vert, nullptr);
    vkDestroyShaderModule(device, frag, nullptr);
    return pipeline;
}

void SceneRenderer::createHostBuffer(VkDeviceSize bytes, VkBufferUsageFlags usage, VkBuffer& buffer,
                                     VkDeviceMemory& memory, void** mapped)
{
    const VkDevice device = context_->device;
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.size = bytes;
    info.usage = usage;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VK_CHECK(vkCreateBuffer(device, &info, nullptr, &buffer));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(device, buffer, &req);
    VkMemoryAllocateInfo alloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    alloc.allocationSize = req.size;
    alloc.memoryTypeIndex = context_->findMemoryType(
        req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    VK_CHECK(vkAllocateMemory(device, &alloc, nullptr, &memory));
    VK_CHECK(vkBindBufferMemory(device, buffer, memory, 0));
    VK_CHECK(vkMapMemory(device, memory, 0, VK_WHOLE_SIZE, 0, mapped));
}

void SceneRenderer::writeDescriptors(FrameResources& f)
{
    VkDescriptorBufferInfo uniform{f.uniform, 0, sizeof(Uniforms)};
    VkDescriptorBufferInfo positions{f.positions.buffer(), 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo materials{f.materials.buffer(), 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet writes[3] = {};
    for (int i = 0; i < 3; ++i) {
        writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        writes[i].dstSet = f.set;
        writes[i].dstBinding = static_cast<uint32_t>(i);
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = i == 0 ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    }
    writes[0].pBufferInfo = &uniform;
    writes[1].pBufferInfo = &positions;
    writes[2].pBufferInfo = &materials;
    vkUpdateDescriptorSets(context_->device, 3, writes, 0, nullptr);
}

void SceneRenderer::setScene(const mpm::Simulation& sim)
{
    const VkDevice device = context_->device;
    vkDeviceWaitIdle(device);

    const int capacity = std::max(sim.particleCapacity(), 1);
    if (capacity != capacity_) {
        capacity_ = capacity;
        for (FrameResources& f : frames_) {
            f.positions.create(*context_, VkDeviceSize(capacity) * 4 * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            f.materials.create(*context_, VkDeviceSize(capacity) * sizeof(int32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            writeDescriptors(f);
        }
    }

    if (lineBuffer_) vkDestroyBuffer(device, lineBuffer_, nullptr);
    if (lineMemory_) vkFreeMemory(device, lineMemory_, nullptr);
    lineBuffer_ = VK_NULL_HANDLE;
    lineMemory_ = VK_NULL_HANDLE;
    const std::vector<uint8_t> lines = buildLines(sim, lineVertexCount_);
    if (!lines.empty()) {
        void* mapped = nullptr;
        createHostBuffer(lines.size(), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, lineBuffer_, lineMemory_, &mapped);
        std::memcpy(mapped, lines.data(), lines.size());
    }
}

int SceneRenderer::uploadParticles(int frame, const mpm::Simulation& sim, mpm::RenderScalar scalar)
{
    FrameResources& f = frames_[frame];
    const int count = sim.writeRenderData(static_cast<float*>(f.positions.cudaPointer()),
                                          static_cast<int32_t*>(f.materials.cudaPointer()), scalar);
    // Vulkan reads the buffers after this returns: the writes must be complete.
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
    return count;
}

void SceneRenderer::draw(VkCommandBuffer cmd, int frame, const Uniforms& uniforms, int particleCount, bool drawLines)
{
    FrameResources& f = frames_[frame];
    std::memcpy(f.uniformMapped, &uniforms, sizeof(Uniforms));
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout_, 0, 1, &f.set, 0, nullptr);
    if (drawLines && lineVertexCount_ > 0) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, linePipeline_);
        const VkDeviceSize offset = 0;
        vkCmdBindVertexBuffers(cmd, 0, 1, &lineBuffer_, &offset);
        vkCmdDraw(cmd, lineVertexCount_, 1, 0, 0);
    }
    if (particleCount > 0) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, particlePipeline_);
        vkCmdDraw(cmd, 4, static_cast<uint32_t>(particleCount), 0, 0);
    }
}

void SceneRenderer::destroy()
{
    if (!context_ || !context_->device) return;
    const VkDevice device = context_->device;
    vkDeviceWaitIdle(device);
    for (FrameResources& f : frames_) {
        f.positions.destroy();
        f.materials.destroy();
        if (f.uniform) vkDestroyBuffer(device, f.uniform, nullptr);
        if (f.uniformMemory) vkFreeMemory(device, f.uniformMemory, nullptr);
        f.uniform = VK_NULL_HANDLE;
        f.uniformMemory = VK_NULL_HANDLE;
    }
    if (lineBuffer_) vkDestroyBuffer(device, lineBuffer_, nullptr);
    if (lineMemory_) vkFreeMemory(device, lineMemory_, nullptr);
    if (descriptorPool_) vkDestroyDescriptorPool(device, descriptorPool_, nullptr);
    if (particlePipeline_) vkDestroyPipeline(device, particlePipeline_, nullptr);
    if (linePipeline_) vkDestroyPipeline(device, linePipeline_, nullptr);
    if (pipelineLayout_) vkDestroyPipelineLayout(device, pipelineLayout_, nullptr);
    if (setLayout_) vkDestroyDescriptorSetLayout(device, setLayout_, nullptr);
    lineBuffer_ = VK_NULL_HANDLE;
    lineMemory_ = VK_NULL_HANDLE;
    descriptorPool_ = VK_NULL_HANDLE;
    particlePipeline_ = linePipeline_ = VK_NULL_HANDLE;
    pipelineLayout_ = VK_NULL_HANDLE;
    setLayout_ = VK_NULL_HANDLE;
    capacity_ = 0;
    context_ = nullptr;
}

} // namespace viewer
