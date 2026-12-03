from conan import ConanFile
from conan.tools.cmake import CMake, CMakeDeps, CMakeToolchain, cmake_layout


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

    # The CUDA Toolkit (and, from Phase 5, the Vulkan SDK) are system
    # installs found by CMake, not Conan packages.

    def requirements(self):
        self.requires("tomlplusplus/3.4.0")
        self.requires("cli11/2.7.2")
        self.requires("nlohmann_json/3.12.0")
        if self.options.with_viewer:
            self.requires("glfw/3.4")
            self.requires("glew/2.2.0")

    def build_requirements(self):
        if self.options.with_tests:
            self.test_requires("catch2/3.16.1")

    def layout(self):
        cmake_layout(self)

    def generate(self):
        CMakeDeps(self).generate()
        tc = CMakeToolchain(self, generator="Ninja Multi-Config")
        tc.cache_variables["MPM_BUILD_VIEWER"] = bool(self.options.with_viewer)
        tc.cache_variables["MPM_BUILD_TESTS"] = bool(self.options.with_tests)
        tc.generate()

    def build(self):
        cmake = CMake(self)
        cmake.configure()
        cmake.build()
        if self.options.with_tests:
            cmake.test()
