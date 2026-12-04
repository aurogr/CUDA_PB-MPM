// Interactive Vulkan + ImGui viewer.
//
// Usage:
//   mpm_viewer [scene.toml] [--set key=value]... [--paused] [--frames N [--screenshot out.png]]
//              [--color material|speed|volume] [--hide-ui] [--validation] [--no-vsync]

#include <CLI/CLI.hpp>

#include <iostream>
#include <string>
#include <vector>

#include "viewerApp.h"

#ifndef MPM_SCENES_DIR
#define MPM_SCENES_DIR "scenes"
#endif

int main(int argc, char* argv[])
{
    viewer::ViewerOptions options;
    options.scenesDir = MPM_SCENES_DIR;
    std::string scene = std::string(MPM_SCENES_DIR) + "/legacy_3d.toml";
    bool noVsync = false;

    CLI::App app{"Interactive MPM viewer (Vulkan + ImGui)"};
    app.add_option("scene", scene, "Scene file (TOML)")->check(CLI::ExistingFile);
    app.add_option("-s,--set", options.overrides, "Override a scene value: path.to.key=value")->take_all();
    app.add_flag("--paused", options.paused, "Start paused");
    app.add_option("--frames", options.frames, "Exit after this many frames (for smoke tests)");
    app.add_option("--screenshot", options.screenshotPath, "With --frames: save the last frame as a PNG");
    app.add_option("--color", options.colorBy, "Colour particles by material, speed or volume (ratio J)")
        ->check(CLI::IsMember({"material", "speed", "volume"}));
    app.add_flag("--hide-ui", options.hideUi, "Start with the panel hidden (H toggles it)");
    app.add_flag("--validation", options.vulkan.validation, "Enable the Vulkan validation layer (needs the Vulkan SDK)");
    app.add_flag("--no-vsync", noVsync, "Present without waiting for vertical sync");
    CLI11_PARSE(app, argc, argv);
    options.scenePath = scene;
    options.vulkan.vsync = !noVsync;

    try {
        viewer::ViewerApp viewerApp(options);
        try {
            viewerApp.loadInitialScene();
        } catch (const std::exception& e) {
            std::cerr << "error: " << e.what() << "\n";
            return 2;
        }
        return viewerApp.run();
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
