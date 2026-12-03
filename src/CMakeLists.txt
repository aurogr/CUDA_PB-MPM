# --- Simulation core: solver, state and math. No graphics dependencies. ---
add_library(mpm_core STATIC
    solver.cu
    simulation.cpp
)
add_library(mpm::core ALIAS mpm_core)

target_sources(mpm_core PUBLIC
    FILE_SET HEADERS
    BASE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}
    FILES
        boundary.h
        constants.h
        cudaCheck.h
        grid.h
        particleSystem.h
        simulation.h
        solver.cuh
        types.h
)

target_link_libraries(mpm_core
    PUBLIC CUDA::cudart_static
    PRIVATE mpm::options
)
set_target_properties(mpm_core PROPERTIES
    CUDA_RUNTIME_LIBRARY Static
)

# --- Legacy OpenGL viewer, kept until the Vulkan viewer replaces it. ---
if(MPM_BUILD_VIEWER)
    find_package(OpenGL REQUIRED)
    find_package(glfw3 REQUIRED CONFIG)
    find_package(GLEW REQUIRED CONFIG)

    add_executable(legacy_viewer
        main.cpp
        render.cpp
        render.h
    )
    target_link_libraries(legacy_viewer PRIVATE
        mpm::core
        mpm::options
        glfw
        GLEW::GLEW
        OpenGL::GL
    )

    # The PySide6 launcher looks for the executable it starts; listed here
    # so it shows up in IDEs.
    add_custom_target(gui_launcher SOURCES ${PROJECT_SOURCE_DIR}/gui/launcher.py)
endif()
