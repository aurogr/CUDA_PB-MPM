#pragma once

// Device-local Vulkan buffers that CUDA writes into directly: the memory is exported by
// Vulkan (an opaque Win32 handle or file descriptor) and imported by CUDA, so particle data
// never goes through the host.

#include <cuda_runtime.h>

#include <array>
#include <cstdint>

#include "vulkanContext.h"

namespace viewer {

// UUID of the current CUDA device, to pick the matching Vulkan physical device.
std::array<uint8_t, 16> cudaDeviceUuid();

class SharedBuffer {
public:
    SharedBuffer() = default;
    SharedBuffer(const SharedBuffer&) = delete;
    SharedBuffer& operator=(const SharedBuffer&) = delete;
    ~SharedBuffer() { destroy(); }

    void create(const VulkanContext& context, VkDeviceSize bytes, VkBufferUsageFlags usage);
    void destroy();

    VkBuffer buffer() const { return buffer_; }
    VkDeviceSize size() const { return size_; }
    // Device pointer to the same memory, for CUDA kernels.
    void* cudaPointer() const { return cudaPointer_; }

private:
    VkDevice device_ = VK_NULL_HANDLE;
    VkBuffer buffer_ = VK_NULL_HANDLE;
    VkDeviceMemory memory_ = VK_NULL_HANDLE;
    VkDeviceSize size_ = 0;
    cudaExternalMemory_t external_ = nullptr;
    void* cudaPointer_ = nullptr;
};

} // namespace viewer
