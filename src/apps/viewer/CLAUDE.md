# src/apps/viewer

`mpm_viewer` is built on Vulkan 1.3 (dynamic rendering, synchronization2) through **volk**,
with GLFW, ImGui 1.92 and stb for PNGs. It needs only a Vulkan driver at run time; there is no
Vulkan SDK on this machine.

## Pieces

- `vulkanContext.*`: instance, device, swapchain, depth buffer, the two frames in flight, and
  screenshot capture.
  - The physical device is the one whose UUID matches the CUDA device.
  - The swapchain format is UNORM, not sRGB, because the palette and ImGui are authored in
    sRGB values.
- `interop.*`: `SharedBuffer`, a device-local Vulkan buffer exported as an opaque Win32 handle
  (an fd on Linux) and imported into CUDA.
  - Each frame slot has its own position and material buffers.
  - CUDA writes them after that slot's fence wait, then `cudaStreamSynchronize`. There are no
    shared semaphores yet.
- `sceneRenderer.*`:
  - Particles are drawn as instanced quads that pull their data from storage buffers.
  - The domain and colliders are a line list. Sticky colliders are drawn in a separate colour.
  - `struct Uniforms` must match the std140 block in `shaders/common.glsl`; a
    `static_assert` checks its size.
- `viewerApp.*`: the ImGui panel, input, real-time pacing, statistics, scene loading and
  screenshots.
- `camera.h`: orbit camera (3D) and pan/zoom camera (2D), producing Vulkan clip space (y down,
  depth from 0 to 1).
- `shaders/`: GLSL. The build compiles each file with glslang into `uint32_t` arrays under
  `build/generated/viewer/shaders/*.h`, which the sources include. A new shader must be added
  to the `foreach` in `src/CMakeLists.txt`.

## Build details

- The ImGui GLFW and Vulkan backends come out of the Conan imgui package. `conanfile.py` copies
  them to `build/generators/imgui_bindings`, which CMake finds through
  `MPM_IMGUI_BINDINGS_DIR`. They are compiled with `IMGUI_IMPL_VULKAN_USE_VOLK`.
- glslang's location comes from Conan as `MPM_GLSLANG_DIR`.

## Checking changes

- Run `mpm_viewer <scene> --frames N --screenshot out.png [--hide-ui] [--color speed|volume]`
  and look at the PNG.
- The CTest tests `mpm_viewer.*` (label `gui`) render a 3D scene and check that the screenshot
  isn't empty.
- Key presses reach the window when it has focus, which can change the colour mode or hide the
  panel in a scripted capture.
- Debug builds enable ImGui's assertions, so run the Debug viewer after UI changes.
