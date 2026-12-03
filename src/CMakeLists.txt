# --- Simulation core: math, state, solvers. No graphics dependencies. ---
add_library(mpm_core STATIC
    core/pbmpm.cu
    core/sampling.cpp
    core/simulation.cpp
    core/simulationImpl.cu
)
add_library(mpm::core ALIAS mpm_core)

target_sources(mpm_core PUBLIC
    FILE_SET HEADERS
    BASE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}
    FILES
        core/colliders.h
        core/cudaCheck.h
        core/deviceBuffer.h
        core/interpolation.h
        core/math.h
        core/params.h
        core/pbmpm.h
        core/pbmpmMaterials.h
        core/sampling.h
        core/simulation.h
        core/state.h
)

target_link_libraries(mpm_core
    PUBLIC CUDA::cudart_static
    PRIVATE mpm::options
)
set_target_properties(mpm_core PROPERTIES
    CUDA_RUNTIME_LIBRARY Static
)

# --- Hard-coded scenes (replaced by scene files in Phase 3). ---
add_library(mpm_scenes STATIC
    scenes/legacyScenes.cpp
)
add_library(mpm::scenes ALIAS mpm_scenes)
target_sources(mpm_scenes PUBLIC
    FILE_SET HEADERS
    BASE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}
    FILES scenes/legacyScenes.h
)
target_link_libraries(mpm_scenes
    PUBLIC mpm::core
    PRIVATE mpm::options
)

# --- Legacy OpenGL viewer, kept until the Vulkan viewer replaces it. ---
if(MPM_BUILD_VIEWER)
    find_package(OpenGL REQUIRED)
    find_package(glfw3 REQUIRED CONFIG)
    find_package(GLEW REQUIRED CONFIG)

    add_executable(legacy_viewer
        apps/legacy_viewer/main.cpp
        apps/legacy_viewer/render.cpp
        apps/legacy_viewer/render.h
    )
    target_link_libraries(legacy_viewer PRIVATE
        mpm::scenes
        mpm::options
        glfw
        GLEW::GLEW
        OpenGL::GL
    )

    # The PySide6 launcher starts legacy_viewer; listed here so it shows up in IDEs.
    add_custom_target(gui_launcher SOURCES ${PROJECT_SOURCE_DIR}/gui/launcher.py)
endif()
