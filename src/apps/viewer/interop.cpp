#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#include "interop.h"

#ifdef _WIN32
#include <vulkan/vulkan_win32.h>
#endif

#include <cstring>
#include <stdexcept>

#include "core/cudaCheck.h"

namespace viewer {

namespace {

#ifdef _WIN32
constexpr VkExternalMemoryHandleTypeFlagBits kHandleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
#else
constexpr VkExternalMemoryHandleTypeFlagBits kHandleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
#endif

} // namespace

std::array<uint8_t, 16> cudaDeviceUuid()
{
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    std::array<uint8_t, 16> uuid{};
    std::memcpy(uuid.data(), prop.uuid.bytes, uuid.size());
    return uuid;
}

void SharedBuffer::create(const VulkanContext& context, VkDeviceSize bytes, VkBufferUsageFlags usage)
{
    destroy();
    device_ = context.device;
    size_ = bytes;

    VkExternalMemoryBufferCreateInfo external{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
    external.handleTypes = kHandleType;
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.pNext = &external;
    info.size = bytes;
    info.usage = usage;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VK_CHECK(vkCreateBuffer(device_, &info, nullptr, &buffer_));

    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(device_, buffer_, &req);
    // A dedicated allocation, so CUDA can import it as such.
    VkMemoryDedicatedAllocateInfo dedicated{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
    dedicated.buffer = buffer_;
    VkExportMemoryAllocateInfo exportInfo{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO};
    exportInfo.pNext = &dedicated;
    exportInfo.handleTypes = kHandleType;
    VkMemoryAllocateInfo alloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    alloc.pNext = &exportInfo;
    alloc.allocationSize = req.size;
    alloc.memoryTypeIndex = context.findMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VK_CHECK(vkAllocateMemory(device_, &alloc, nullptr, &memory_));
    VK_CHECK(vkBindBufferMemory(device_, buffer_, memory_, 0));

    cudaExternalMemoryHandleDesc desc{};
    desc.size = req.size;
    desc.flags = cudaExternalMemoryDedicated;
#ifdef _WIN32
    auto getHandle = reinterpret_cast<PFN_vkGetMemoryWin32HandleKHR>(
        vkGetDeviceProcAddr(device_, "vkGetMemoryWin32HandleKHR"));
    if (!getHandle) throw std::runtime_error("vkGetMemoryWin32HandleKHR is not available");
    VkMemoryGetWin32HandleInfoKHR handleInfo{VK_STRUCTURE_TYPE_MEMORY_GET_WIN32_HANDLE_INFO_KHR};
    handleInfo.memory = memory_;
    handleInfo.handleType = kHandleType;
    HANDLE handle = nullptr;
    VK_CHECK(getHandle(device_, &handleInfo, &handle));
    desc.type = cudaExternalMemoryHandleTypeOpaqueWin32;
    desc.handle.win32.handle = handle;
    const cudaError_t imported = cudaImportExternalMemory(&external_, &desc);
    CloseHandle(handle); // CUDA holds its own reference to the memory
    CUDA_CHECK(imported);
#else
    auto getFd = reinterpret_cast<PFN_vkGetMemoryFdKHR>(vkGetDeviceProcAddr(device_, "vkGetMemoryFdKHR"));
    if (!getFd) throw std::runtime_error("vkGetMemoryFdKHR is not available");
    VkMemoryGetFdInfoKHR fdInfo{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR};
    fdInfo.memory = memory_;
    fdInfo.handleType = kHandleType;
    int fd = -1;
    VK_CHECK(getFd(device_, &fdInfo, &fd));
    desc.type = cudaExternalMemoryHandleTypeOpaqueFd;
    desc.handle.fd = fd; // ownership passes to CUDA
    CUDA_CHECK(cudaImportExternalMemory(&external_, &desc));
#endif

    cudaExternalMemoryBufferDesc bufferDesc{};
    bufferDesc.offset = 0;
    bufferDesc.size = bytes;
    CUDA_CHECK(cudaExternalMemoryGetMappedBuffer(&cudaPointer_, external_, &bufferDesc));
}

void SharedBuffer::destroy()
{
    if (cudaPointer_) cudaFree(cudaPointer_);
    if (external_) cudaDestroyExternalMemory(external_);
    cudaPointer_ = nullptr;
    external_ = nullptr;
    if (device_) {
        if (buffer_) vkDestroyBuffer(device_, buffer_, nullptr);
        if (memory_) vkFreeMemory(device_, memory_, nullptr);
    }
    buffer_ = VK_NULL_HANDLE;
    memory_ = VK_NULL_HANDLE;
    size_ = 0;
}

} // namespace viewer
