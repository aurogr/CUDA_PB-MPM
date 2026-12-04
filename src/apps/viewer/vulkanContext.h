#pragma once

// Vulkan instance, device, swapchain and per-frame synchronisation for one window.
// Vulkan 1.3 with dynamic rendering and synchronization2; the device is the one CUDA runs on
// (matched by UUID) so that buffers can be shared with the simulation.

#include "vk.h"

#include <GLFW/glfw3.h>

#include <array>
#include <cstdint>
#include <vector>

namespace viewer {

inline constexpr int kFramesInFlight = 2;

struct VulkanOptions {
    bool validation = false; // enable VK_LAYER_KHRONOS_validation if it is installed
    bool vsync = true;
};

class VulkanContext {
public:
    struct Frame {
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        VkFence inFlight = VK_NULL_HANDLE;
        VkSemaphore imageAvailable = VK_NULL_HANDLE;
    };

    VulkanContext() = default;
    VulkanContext(const VulkanContext&) = delete;
    VulkanContext& operator=(const VulkanContext&) = delete;
    ~VulkanContext() { destroy(); }

    // cudaDeviceUuid: the 16-byte UUID of the CUDA device the simulation uses.
    void create(GLFWwindow* window, const std::array<uint8_t, 16>& cudaDeviceUuid, const VulkanOptions& options);
    void destroy();

    // Waits until frame slot `frame` is free and acquires a swapchain image. Returns false if
    // the swapchain had to be recreated (skip this frame).
    bool beginFrame(int frame, uint32_t& imageIndex);
    // Submits the frame's command buffer and presents the image.
    void endFrame(int frame, uint32_t imageIndex);

    // Records the layout transitions and begins dynamic rendering into the swapchain image
    // and the depth buffer, cleared to `clear`.
    void beginRendering(VkCommandBuffer cmd, uint32_t imageIndex, const float clear[4]);
    void endRendering(VkCommandBuffer cmd, uint32_t imageIndex);

    // Screenshots. recordCapture copies the swapchain image into host memory; call it after
    // endRendering and before endFrame. readCapture then waits for that frame and returns
    // tightly packed RGBA8 rows (top row first) of size captureExtent().
    void recordCapture(VkCommandBuffer cmd, uint32_t imageIndex);
    std::vector<uint8_t> readCapture(int frame);
    VkExtent2D captureExtent() const { return captureExtent_; }

    uint32_t findMemoryType(uint32_t typeBits, VkMemoryPropertyFlags properties) const;

    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    uint32_t queueFamily = 0;
    VkQueue queue = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties deviceProperties{};

    VkFormat colorFormat = VK_FORMAT_UNDEFINED;
    VkFormat depthFormat = VK_FORMAT_D32_SFLOAT;
    VkExtent2D extent{};
    uint32_t minImageCount = 2;
    uint32_t imageCount() const { return static_cast<uint32_t>(images_.size()); }

    std::array<Frame, kFramesInFlight> frames{};

private:
    void createInstance(const VulkanOptions& options);
    void pickPhysicalDevice(const std::array<uint8_t, 16>& cudaDeviceUuid);
    void createDevice();
    void createSwapchain();
    void destroySwapchain();
    void recreateSwapchain();

    GLFWwindow* window_ = nullptr;
    bool vsync_ = true;
    VkDebugUtilsMessengerEXT messenger_ = VK_NULL_HANDLE;
    VkSurfaceKHR surface_ = VK_NULL_HANDLE;
    VkCommandPool commandPool_ = VK_NULL_HANDLE;

    VkSwapchainKHR swapchain_ = VK_NULL_HANDLE;
    std::vector<VkImage> images_;
    std::vector<VkImageView> imageViews_;
    std::vector<VkSemaphore> renderFinished_; // per swapchain image
    VkImage depthImage_ = VK_NULL_HANDLE;
    VkDeviceMemory depthMemory_ = VK_NULL_HANDLE;
    VkImageView depthView_ = VK_NULL_HANDLE;

    VkBuffer captureBuffer_ = VK_NULL_HANDLE;
    VkDeviceMemory captureMemory_ = VK_NULL_HANDLE;
    VkDeviceSize captureBytes_ = 0;
    VkExtent2D captureExtent_{};
};

} // namespace viewer
