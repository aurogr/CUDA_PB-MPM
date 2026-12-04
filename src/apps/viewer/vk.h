#pragma once

// Vulkan through volk: no link-time dependency on the loader, so the viewer needs only a
// Vulkan driver at run time (no SDK). Include this before GLFW so glfwCreateWindowSurface is
// declared.

#include <volk.h>

namespace viewer {

[[noreturn]] void vkFail(VkResult result, const char* expression, const char* file, int line);

} // namespace viewer

#define VK_CHECK(expr)                                                                          \
    do {                                                                                        \
        const VkResult vkCheckResult_ = (expr);                                                 \
        if (vkCheckResult_ != VK_SUCCESS) ::viewer::vkFail(vkCheckResult_, #expr, __FILE__, __LINE__); \
    } while (0)
