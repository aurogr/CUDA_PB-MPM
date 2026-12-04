# --- Simulation core: math, state, solvers. No graphics dependencies. ---
add_library(mpm_core STATIC
    core/device.cpp
    core/sampling.cpp
    core/simulation.cpp
    core/simulationImpl.cu
    core/solvers/gridTransfer.cu
    core/solvers/profiler.cpp
    core/solvers/mls/mls.cu
    core/solvers/pbmpm/pbmpm.cu
)
add_library(mpm::core ALIAS mpm_core)

target_sources(mpm_core PUBLIC
    FILE_SET HEADERS
    BASE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}
    FILES
        core/colliders.h
        core/constitutive/elasticity.h
        core/constitutive/hyperelastic.h
        core/constitutive/kinematics.h
        core/constitutive/plasticity.h
        core/cudaCheck.h
        core/device.h
        core/deviceBuffer.h
        core/interpolation.h
        core/math.h
        core/params.h
        core/sampling.h
        core/simulation.h
        core/solvers/collision.h
        core/solvers/gridTransfer.h
        core/solvers/launch.h
        core/solvers/mls/mls.h
        core/solvers/pbmpm/constraints.h
        core/solvers/pbmpm/pbmpm.h
        core/solvers/solver.h
        core/state.h
)

target_link_libraries(mpm_core
    PUBLIC CUDA::cudart_static
    PRIVATE mpm::options
)
set_target_properties(mpm_core PROPERTIES
    CUDA_RUNTIME_LIBRARY Static
)

# --- Scene files (TOML) -> Simulation. ---
find_package(tomlplusplus REQUIRED CONFIG)

add_library(mpm_scene STATIC
    scene/scene.cpp
)
add_library(mpm::scene ALIAS mpm_scene)
target_sources(mpm_scene PUBLIC
    FILE_SET HEADERS
    BASE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}
    FILES scene/scene.h
)
target_link_libraries(mpm_scene
    PUBLIC mpm::core
    PRIVATE mpm::options tomlplusplus::tomlplusplus
)

# --- Run outputs: metrics, snapshots, build information. ---
set(MPM_GENERATED_DIR ${PROJECT_BINARY_DIR}/generated)
set(MPM_BUILDINFO_SOURCE ${MPM_GENERATED_DIR}/buildInfo.cpp)
set(MPM_BUILDINFO_COMMAND ${CMAKE_COMMAND} -DSOURCE_DIR=${PROJECT_SOURCE_DIR} -DOUT=${MPM_BUILDINFO_SOURCE}
    -P ${PROJECT_SOURCE_DIR}/cmake/BuildInfo.cmake)
# Generate once at configure time so the file exists, then refresh on every build.
file(MAKE_DIRECTORY ${MPM_GENERATED_DIR})
execute_process(COMMAND ${MPM_BUILDINFO_COMMAND})
add_custom_target(mpm_buildinfo
    COMMAND ${MPM_BUILDINFO_COMMAND}
    BYPRODUCTS ${MPM_BUILDINFO_SOURCE}
    COMMENT "Updating git revision"
)

add_library(mpm_io STATIC
    io/metrics.cpp
    io/ply.cpp
    ${MPM_BUILDINFO_SOURCE}
)
add_library(mpm::io ALIAS mpm_io)
add_dependencies(mpm_io mpm_buildinfo)
target_sources(mpm_io PUBLIC
    FILE_SET HEADERS
    BASE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}
    FILES io/buildInfo.h io/metrics.h io/ply.h
)
target_link_libraries(mpm_io
    PUBLIC mpm::core
    PRIVATE mpm::options
)

# --- Headless runner. ---
find_package(CLI11 REQUIRED CONFIG)
find_package(nlohmann_json REQUIRED CONFIG)

add_executable(mpm_run apps/mpm_run/main.cpp)
target_link_libraries(mpm_run PRIVATE
    mpm::scene
    mpm::io
    mpm::options
    CLI11::CLI11
    nlohmann_json::nlohmann_json
)

# --- Interactive viewer: Vulkan (through volk) + ImGui, particles shared with CUDA. ---
if(MPM_BUILD_VIEWER)
    find_package(glfw3 REQUIRED CONFIG)
    find_package(volk REQUIRED CONFIG)
    find_package(VulkanHeaders REQUIRED CONFIG)
    find_package(imgui REQUIRED CONFIG)
    find_package(stb REQUIRED CONFIG)

    # Shaders are compiled to SPIR-V and embedded as uint32_t arrays (no files to ship).
    find_program(MPM_GLSLANG NAMES glslang glslangValidator HINTS ${MPM_GLSLANG_DIR} REQUIRED)
    set(MPM_SHADER_DIR ${CMAKE_CURRENT_SOURCE_DIR}/apps/viewer/shaders)
    set(MPM_SHADER_OUT ${PROJECT_BINARY_DIR}/generated/viewer/shaders)
    file(MAKE_DIRECTORY ${MPM_SHADER_OUT})
    set(MPM_SHADER_HEADERS)
    foreach(shader particles.vert particles.frag lines.vert lines.frag)
        # particles.vert -> kParticlesVert
        string(REGEX MATCH "^[a-z]+" stem ${shader})
        string(REGEX MATCH "[a-z]+$" stage ${shader})
        string(SUBSTRING ${stem} 0 1 first)
        string(TOUPPER ${first} first)
        string(SUBSTRING ${stem} 1 -1 rest)
        string(SUBSTRING ${stage} 0 1 stageFirst)
        string(TOUPPER ${stageFirst} stageFirst)
        string(SUBSTRING ${stage} 1 -1 stageRest)
        set(var k${first}${rest}${stageFirst}${stageRest})
        set(out ${MPM_SHADER_OUT}/${shader}.h)
        add_custom_command(
            OUTPUT ${out}
            COMMAND ${MPM_GLSLANG} -V --target-env vulkan1.3 --vn ${var} -o ${out} ${MPM_SHADER_DIR}/${shader}
            DEPENDS ${MPM_SHADER_DIR}/${shader} ${MPM_SHADER_DIR}/common.glsl
            COMMENT "Compiling shader ${shader}"
            VERBATIM
        )
        list(APPEND MPM_SHADER_HEADERS ${out})
    endforeach()

    # ImGui's GLFW and Vulkan backends, copied out of the imgui package by conanfile.py.
    add_library(mpm_imgui_backends STATIC
        ${MPM_IMGUI_BINDINGS_DIR}/imgui_impl_glfw.cpp
        ${MPM_IMGUI_BINDINGS_DIR}/imgui_impl_vulkan.cpp
    )
    target_include_directories(mpm_imgui_backends PUBLIC ${MPM_IMGUI_BINDINGS_DIR})
    target_compile_definitions(mpm_imgui_backends PUBLIC IMGUI_IMPL_VULKAN_USE_VOLK)
    target_link_libraries(mpm_imgui_backends PUBLIC imgui::imgui glfw volk::volk vulkan-headers::vulkan-headers)

    add_executable(mpm_viewer
        apps/viewer/main.cpp
        apps/viewer/camera.h
        apps/viewer/interop.cpp
        apps/viewer/interop.h
        apps/viewer/sceneRenderer.cpp
        apps/viewer/sceneRenderer.h
        apps/viewer/screenshot.cpp
        apps/viewer/screenshot.h
        apps/viewer/viewerApp.cpp
        apps/viewer/viewerApp.h
        apps/viewer/vk.h
        apps/viewer/vulkanContext.cpp
        apps/viewer/vulkanContext.h
        apps/viewer/shaders/common.glsl
        apps/viewer/shaders/lines.frag
        apps/viewer/shaders/lines.vert
        apps/viewer/shaders/particles.frag
        apps/viewer/shaders/particles.vert
        ${MPM_SHADER_HEADERS}
    )
    target_include_directories(mpm_viewer PRIVATE ${PROJECT_BINARY_DIR}/generated/viewer)
    target_compile_definitions(mpm_viewer PRIVATE MPM_SCENES_DIR="${PROJECT_SOURCE_DIR}/scenes")
    target_link_libraries(mpm_viewer PRIVATE
        mpm::scene
        mpm::options
        mpm_imgui_backends
        CLI11::CLI11
        stb::stb
    )

    # --- Legacy OpenGL viewer and its PySide6 launcher, kept for comparison for now. ---
    find_package(OpenGL REQUIRED)
    find_package(GLEW REQUIRED CONFIG)

    add_executable(legacy_viewer
        apps/legacy_viewer/main.cpp
        apps/legacy_viewer/render.cpp
        apps/legacy_viewer/render.h
    )
    target_compile_definitions(legacy_viewer PRIVATE MPM_SCENES_DIR="${PROJECT_SOURCE_DIR}/scenes")
    target_link_libraries(legacy_viewer PRIVATE
        mpm::scene
        mpm::options
        glfw
        GLEW::GLEW
        OpenGL::GL
    )

    # The PySide6 launcher starts legacy_viewer; listed here so it shows up in IDEs.
    add_custom_target(gui_launcher SOURCES ${PROJECT_SOURCE_DIR}/gui/launcher.py)
endif()
