#pragma once

// The interactive viewer: loads scene files, runs the simulation in real time and exposes
// its parameters through an ImGui panel (replacing the PySide6 launcher of the legacy viewer).

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "camera.h"
#include "core/simulation.h"
#include "scene/scene.h"
#include "sceneRenderer.h"
#include "vulkanContext.h"

struct GLFWwindow;

namespace viewer {

struct ViewerOptions {
    std::filesystem::path scenePath;
    std::vector<std::string> overrides;
    std::filesystem::path scenesDir; // listed in the scene picker
    bool paused = false;
    int frames = -1; // exit after this many frames (smoke tests); < 0 runs until closed
    std::filesystem::path screenshotPath; // with frames: save the last frame here
    bool hideUi = false;
    std::string colorBy = "material"; // material, speed or volume
    VulkanOptions vulkan;
};

class ViewerApp {
public:
    explicit ViewerApp(ViewerOptions options);
    ~ViewerApp();
    ViewerApp(const ViewerApp&) = delete;
    ViewerApp& operator=(const ViewerApp&) = delete;

    // Loads the scene given in the options; throws if it fails.
    void loadInitialScene();
    // Returns the process exit code.
    int run();

private:
    enum class Pacing { RealTime, FixedSteps };
    enum class ColorBy { Material = 0, Speed = 1, VolumeRatio = 2 };

    // Replaces the current scene; on failure keeps the old one and records the error.
    bool loadScene(const std::filesystem::path& path, const std::vector<std::string>& overrides);
    void initImGui();
    void handleInput();
    void advance(double frameSeconds);
    void drawUi();
    void drawSceneSection();
    void drawRunSection();
    void drawMaterialsSection();
    void drawEmittersSection();
    void drawViewSection();
    void drawPerformanceSection();
    Uniforms makeUniforms() const;
    // The part of the window right of the panel, where the scene is drawn (pixels).
    VkRect2D sceneRect() const;
    float sceneAspect() const;
    void updateTitle();
    std::filesystem::path defaultScreenshotPath() const;

    ViewerOptions options_;
    GLFWwindow* window_ = nullptr;
    VulkanContext context_;
    SceneRenderer renderer_;
    Camera camera_;

    std::filesystem::path scenePath_;
    std::vector<std::string> overrides_;
    mpm::scene::SceneDesc scene_;
    std::unique_ptr<mpm::Simulation> sim_;
    std::vector<std::filesystem::path> sceneFiles_;
    std::string loadError_;

    // Run control.
    bool paused_ = false;
    bool stepOnce_ = false;
    Pacing pacing_ = Pacing::RealTime;
    int stepsPerFrame_ = 10;
    double accumulator_ = 0.0;

    // View.
    ColorBy colorBy_ = ColorBy::Material;
    float speedMax_ = 3.0f;      // m/s at the top of the colour map
    float volumeSpan_ = 0.2f;    // J in [1 - span, 1 + span]
    float radiusCells_ = 0.25f;  // particle radius in cells
    bool showLines_ = true;
    bool hideUi_ = false;
    float panelWidth_ = 0.0f; // framebuffer pixels
    bool captureRequested_ = false;
    std::string lastScreenshot_;
    bool profiling_ = false;

    // Statistics, refreshed twice a second.
    struct Stats {
        double fps = 0.0;
        double frameMs = 0.0;
        double stepsPerSecond = 0.0;
        double simMsPerStep = 0.0;   // wall time of stepping, including the render copy
        double realTimeFactor = 0.0;
        mpm::PhaseTimings phases;    // per step, when profiling
    } stats_;
    double statsWindow_ = 0.0;
    int statsFrames_ = 0;
    int64_t statsSteps_ = 0;
    double statsSimSeconds_ = 0.0;
    double statsSimTime_ = 0.0;
    int particleCount_ = 0;
};

} // namespace viewer
