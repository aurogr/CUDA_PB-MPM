cmake_minimum_required(VERSION 3.25)

# Must be set before project(): enabling CUDA fills in a default architecture
# otherwise. "native" targets the GPUs present at configure time.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native CACHE STRING "CUDA architectures to build for")
endif()

project(xpb_mpm VERSION 0.1.0 LANGUAGES CXX CUDA)

option(MPM_BUILD_VIEWER "Build the interactive viewer" ON)
option(MPM_BUILD_TESTS "Build the unit tests" ON)
option(MPM_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Executables land in <build>/bin/<Config>/ (multi-config generators append the config).
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/bin)

find_package(CUDAToolkit REQUIRED)

# Shared compile settings, linked privately by every project target.
add_library(mpm_options INTERFACE)
add_library(mpm::options ALIAS mpm_options)
target_compile_options(mpm_options INTERFACE
    $<$<COMPILE_LANG_AND_ID:CXX,MSVC>:/W4 /wd4324 /permissive- /Zc:__cplusplus /utf-8>
    $<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang>:-Wall -Wextra>
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>>:-Xcompiler=/Zc:__cplusplus,/Zc:preprocessor,/utf-8,/wd4324>
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Debug>>:-lineinfo>
)
if(MPM_WARNINGS_AS_ERRORS)
    target_compile_options(mpm_options INTERFACE
        $<$<COMPILE_LANG_AND_ID:CXX,MSVC>:/WX>
        $<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang>:-Werror>
    )
endif()
target_compile_definitions(mpm_options INTERFACE
    $<$<CXX_COMPILER_ID:MSVC>:NOMINMAX _USE_MATH_DEFINES>
)

add_subdirectory(src)

if(MPM_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
