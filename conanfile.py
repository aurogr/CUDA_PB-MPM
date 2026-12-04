import os

from conan import ConanFile
from conan.tools.cmake import CMake, CMakeDeps, CMakeToolchain, cmake_layout
from conan.tools.files import copy


class XpbMpmConan(ConanFile):
    name = "xpb-mpm"
    settings = "os", "arch", "compiler", "build_type"
    options = {
        "with_viewer": [True, False],
        "with_tests": [True, False],
    }
    default_options = {
        "with_viewer": True,
        "with_tests": True,
        # Static third-party libraries: no DLLs to copy next to the executables.
        "glfw/*:shared": False,
        "glew/*:shared": False,
    }

    # The CUDA Toolkit is a system install found by CMake. Vulkan needs no SDK: volk loads
    # the driver's loader (vulkan-1.dll / libvulkan.so) at run time, and glslang compiles
    # the shaders at build time.

    def requirements(self):
        self.requires("tomlplusplus/3.4.0")
        self.requires("cli11/2.7.2")
        self.requires("nlohmann_json/3.12.0")
        if self.options.with_viewer:
            self.requires("glfw/3.4")
            self.requires("glew/2.2.0")  # legacy OpenGL viewer
            self.requires("volk/1.4.357.0")
            self.requires("vulkan-headers/1.4.357.0")
            self.requires("imgui/1.92.9b")
            self.requires("stb/cci.20240531")  # PNG screenshots

    def build_requirements(self):
        if self.options.with_viewer:
            self.tool_requires("glslang/1.4.357.0")
        if self.options.with_tests:
            self.test_requires("catch2/3.16.1")

    def layout(self):
        cmake_layout(self)

    def generate(self):
        CMakeDeps(self).generate()
        tc = CMakeToolchain(self, generator="Ninja Multi-Config")
        tc.cache_variables["MPM_BUILD_VIEWER"] = bool(self.options.with_viewer)
        tc.cache_variables["MPM_BUILD_TESTS"] = bool(self.options.with_tests)
        if self.options.with_viewer:
            # ImGui ships its platform and renderer backends as sources; the viewer compiles
            # the GLFW and Vulkan ones.
            imgui = self.dependencies["imgui"].package_folder
            bindings = os.path.join(self.generators_folder, "imgui_bindings")
            for pattern in ("imgui_impl_glfw.*", "imgui_impl_vulkan.*"):
                copy(self, pattern, os.path.join(imgui, "res", "bindings"), bindings)
            tc.cache_variables["MPM_IMGUI_BINDINGS_DIR"] = bindings.replace("\\", "/")
            glslang = self.dependencies.build["glslang"].cpp_info.bindirs[0]
            tc.cache_variables["MPM_GLSLANG_DIR"] = glslang.replace("\\", "/")
        tc.generate()

    def build(self):
        cmake = CMake(self)
        cmake.configure()
        cmake.build()
        if self.options.with_tests:
            cmake.test()
