#include "viewerApp.h"

#include "vk.h" // before GLFW

#include <GLFW/glfw3.h>
#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_vulkan.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>

#include "core/constitutive/hyperelastic.h"
#include "interop.h"
#include "screenshot.h"

namespace viewer {
namespace {

using Clock = std::chrono::steady_clock;

// Material identity colours: categorical, assigned by material index in a fixed order
// (dark-surface steps of the reference palette). Scenes rarely have more than three.
constexpr uint32_t kCategorical[8] = {0x338ced, 0xe76624, 0x00a888, 0xd28e05, 0xe24d8b, 0x0aac23, 0x9887ef, 0xeb6263};
constexpr float kBackground[4] = {0.098f, 0.098f, 0.098f, 1.0f}; // #191919

// 0xRRGGBB -> packed RGBA8 as the shader unpacks it (R in the low byte).
uint32_t packRgba(uint32_t hex)
{
    return ((hex >> 16) & 0xFF) | (((hex >> 8) & 0xFF) << 8) | ((hex & 0xFF) << 16) | 0xFF000000u;
}

ImVec4 toImVec4(uint32_t hex)
{
    return {((hex >> 16) & 0xFF) / 255.0f, ((hex >> 8) & 0xFF) / 255.0f, (hex & 0xFF) / 255.0f, 1.0f};
}

// CPU copies of the shader colour maps, for the legend.
ImU32 viridis(float t)
{
    const float c[7][3] = {{0.2777273f, 0.0054073f, 0.3340998f},   {0.1050930f, 1.4046135f, 1.3845902f},
                           {-0.3308618f, 0.2148476f, 0.0950952f},  {-4.6342305f, -5.7991010f, -19.3324410f},
                           {6.2282699f, 14.1799334f, 56.6905526f}, {4.7763850f, -13.7451454f, -65.3530326f},
                           {-5.4354559f, 4.6458526f, 26.3124352f}};
    float rgb[3];
    for (int k = 0; k < 3; ++k) {
        float v = c[6][k];
        for (int i = 5; i >= 0; --i) v = c[i][k] + t * v;
        rgb[k] = std::clamp(v, 0.0f, 1.0f);
    }
    return ImGui::ColorConvertFloat4ToU32({rgb[0], rgb[1], rgb[2], 1.0f});
}

ImU32 diverging(float t)
{
    const float low[3] = {0.200f, 0.549f, 0.929f}, mid[3] = {0.741f, 0.741f, 0.741f}, high[3] = {0.922f, 0.384f, 0.388f};
    float rgb[3];
    for (int k = 0; k < 3; ++k)
        rgb[k] = t < 0.5f ? low[k] + (mid[k] - low[k]) * 2 * t : mid[k] + (high[k] - mid[k]) * (2 * t - 1);
    return ImGui::ColorConvertFloat4ToU32({rgb[0], rgb[1], rgb[2], 1.0f});
}

// Horizontal colour-map bar with labels at both ends (and the centre, if given).
template <typename Map>
void colorBar(Map map, const char* left, const char* centre, const char* right)
{
    const float width = ImGui::GetContentRegionAvail().x, height = ImGui::GetFrameHeight() * 0.6f;
    const ImVec2 p = ImGui::GetCursorScreenPos();
    ImDrawList* draw = ImGui::GetWindowDrawList();
    const int segments = 32;
    for (int i = 0; i < segments; ++i) {
        const float x0 = p.x + width * i / segments, x1 = p.x + width * (i + 1) / segments;
        const ImU32 a = map(float(i) / segments), b = map(float(i + 1) / segments);
        draw->AddRectFilledMultiColor({x0, p.y}, {x1, p.y + height}, a, b, b, a);
    }
    ImGui::Dummy({width, height});
    ImGui::TextUnformatted(left);
    if (centre) {
        ImGui::SameLine(0.5f * (width - ImGui::CalcTextSize(centre).x));
        ImGui::TextUnformatted(centre);
    }
    ImGui::SameLine(width - ImGui::CalcTextSize(right).x);
    ImGui::TextUnformatted(right);
}

void checkVk(VkResult result)
{
    if (result != VK_SUCCESS) std::cerr << "[imgui] Vulkan error " << result << "\n";
}

// Particles per cell along an axis, the densest body or emitter in the scene.
float densestParticlesPerCell(const mpm::scene::SceneDesc& scene)
{
    float ppc = 0.0f;
    for (const auto& b : scene.bodies) ppc = std::max(ppc, b.particlesPerCell);
    for (const auto& e : scene.emitters) ppc = std::max(ppc, e.particlesPerCell);
    return ppc > 0.0f ? ppc : 2.0f;
}

} // namespace

ViewerApp::ViewerApp(ViewerOptions options) : options_(std::move(options))
{
    paused_ = options_.paused;
    hideUi_ = options_.hideUi;
    colorBy_ = options_.colorBy == "speed"    ? ColorBy::Speed
               : options_.colorBy == "volume" ? ColorBy::VolumeRatio
                                              : ColorBy::Material;
    if (!glfwInit()) throw std::runtime_error("could not initialise GLFW");
    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    window_ = glfwCreateWindow(1600, 900, "mpm_viewer", nullptr, nullptr);
    if (!window_) {
        glfwTerminate();
        throw std::runtime_error("could not create a window");
    }
    context_.create(window_, cudaDeviceUuid(), options_.vulkan);
    renderer_.create(context_);
    initImGui();

    std::error_code ec;
    for (const auto& entry : std::filesystem::recursive_directory_iterator(options_.scenesDir, ec))
        if (entry.path().extension() == ".toml") sceneFiles_.push_back(entry.path());
    std::sort(sceneFiles_.begin(), sceneFiles_.end());
}

ViewerApp::~ViewerApp()
{
    if (context_.device) vkDeviceWaitIdle(context_.device);
    ImGui_ImplVulkan_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
    renderer_.destroy();
    sim_.reset();
    context_.destroy();
    if (window_) glfwDestroyWindow(window_);
    glfwTerminate();
}

void ViewerApp::initImGui()
{
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr; // no imgui.ini in the working directory
    ImGui::StyleColorsDark();
    float scale = 1.0f, unused = 1.0f;
    glfwGetWindowContentScale(window_, &scale, &unused);
    ImGuiStyle& style = ImGui::GetStyle();
    style.ScaleAllSizes(scale);
    style.FontScaleDpi = scale;
    style.WindowRounding = 0.0f;
    panelWidth_ = 380.0f * scale; // refined each frame in drawUi

    ImGui_ImplGlfw_InitForVulkan(window_, true);
    ImGui_ImplVulkan_InitInfo info{};
    info.ApiVersion = VK_API_VERSION_1_3;
    info.Instance = context_.instance;
    info.PhysicalDevice = context_.physicalDevice;
    info.Device = context_.device;
    info.QueueFamily = context_.queueFamily;
    info.Queue = context_.queue;
    info.DescriptorPoolSize = IMGUI_IMPL_VULKAN_MINIMUM_SAMPLED_IMAGE_POOL_SIZE + IMGUI_IMPL_VULKAN_MINIMUM_SAMPLER_POOL_SIZE;
    info.MinImageCount = context_.minImageCount;
    info.ImageCount = std::max(context_.imageCount(), context_.minImageCount);
    info.UseDynamicRendering = true;
    info.PipelineInfoMain.PipelineRenderingCreateInfo = {VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    info.PipelineInfoMain.PipelineRenderingCreateInfo.colorAttachmentCount = 1;
    info.PipelineInfoMain.PipelineRenderingCreateInfo.pColorAttachmentFormats = &context_.colorFormat;
    info.PipelineInfoMain.PipelineRenderingCreateInfo.depthAttachmentFormat = context_.depthFormat;
    info.CheckVkResultFn = checkVk;
    if (!ImGui_ImplVulkan_Init(&info)) throw std::runtime_error("could not initialise the ImGui Vulkan backend");
}

void ViewerApp::loadInitialScene()
{
    if (!loadScene(options_.scenePath, options_.overrides)) throw std::runtime_error(loadError_);
}

bool ViewerApp::loadScene(const std::filesystem::path& path, const std::vector<std::string>& overrides)
{
    try {
        mpm::scene::SceneDesc scene = mpm::scene::loadScene(path, overrides);
        // The renderer must stop reading the old buffers before the old simulation goes.
        vkDeviceWaitIdle(context_.device);
        sim_.reset();
        auto sim = mpm::scene::buildSimulation(scene);
        scene_ = std::move(scene);
        sim_ = std::move(sim);
    } catch (const std::exception& e) {
        loadError_ = path.filename().string() + ": " + e.what();
        std::cerr << "error: " << loadError_ << "\n";
        return false;
    }
    loadError_.clear();
    scenePath_ = path;
    overrides_ = overrides;
    for (const std::string& w : scene_.warnings) std::cerr << "warning: " << w << "\n";

    sim_->setProfiling(profiling_);
    renderer_.setScene(*sim_);
    const mpm::SimParams& p = sim_->params();
    camera_.frame(p.dim, {0, 0, 0}, {p.cells[0] * p.dx, p.cells[1] * p.dx, p.dim == 3 ? p.cells[2] * p.dx : 0.0f},
                  sceneAspect());
    radiusCells_ = 0.5f / densestParticlesPerCell(scene_);
    accumulator_ = 0.0;
    particleCount_ = sim_->particleCount();
    updateTitle();
    return true;
}

std::filesystem::path ViewerApp::defaultScreenshotPath() const
{
    return std::filesystem::path("screenshots") /
           (scene_.name + "_step" + std::to_string(sim_->stepCount()) + ".png");
}

void ViewerApp::updateTitle()
{
    const std::string title =
        "mpm_viewer - " + std::string(mpm::solverName(sim_->params().solver)) + ": " + scene_.name;
    glfwSetWindowTitle(window_, title.c_str());
}

int ViewerApp::run()
{
    int frame = 0;
    int64_t frameNumber = 0;
    auto previous = Clock::now();
    while (!glfwWindowShouldClose(window_)) {
        if (options_.frames >= 0 && frameNumber >= options_.frames) break;
        glfwPollEvents();
        const auto now = Clock::now();
        const double frameSeconds = std::chrono::duration<double>(now - previous).count();
        previous = now;

        ImGui_ImplVulkan_NewFrame();
        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();
        handleInput();
        if (!hideUi_) drawUi();
        ImGui::Render();

        advance(frameSeconds);

        uint32_t image = 0;
        if (!context_.beginFrame(frame, image)) continue;
        const mpm::RenderScalar scalar =
            colorBy_ == ColorBy::Speed ? mpm::RenderScalar::Speed : mpm::RenderScalar::VolumeRatio;
        particleCount_ = renderer_.uploadParticles(frame, *sim_, scalar);

        VkCommandBuffer cmd = context_.frames[frame].cmd;
        VK_CHECK(vkResetCommandBuffer(cmd, 0));
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_CHECK(vkBeginCommandBuffer(cmd, &begin));
        context_.beginRendering(cmd, image, kBackground);
        const VkRect2D rect = sceneRect();
        const VkViewport viewport{float(rect.offset.x), 0.0f, float(rect.extent.width), float(rect.extent.height),
                                  0.0f, 1.0f};
        vkCmdSetViewport(cmd, 0, 1, &viewport);
        vkCmdSetScissor(cmd, 0, 1, &rect);
        renderer_.draw(cmd, frame, makeUniforms(), particleCount_, showLines_); // ImGui sets its own viewport
        ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), cmd);
        context_.endRendering(cmd, image);
        const bool lastFrame = options_.frames >= 0 && frameNumber + 1 == options_.frames;
        const bool capture = captureRequested_ || (lastFrame && !options_.screenshotPath.empty());
        if (capture) context_.recordCapture(cmd, image);
        VK_CHECK(vkEndCommandBuffer(cmd));
        context_.endFrame(frame, image);
        if (capture) {
            const std::filesystem::path path =
                captureRequested_ || options_.screenshotPath.empty() ? defaultScreenshotPath() : options_.screenshotPath;
            captureRequested_ = false;
            const VkExtent2D size = context_.captureExtent();
            try {
                writePng(path, context_.readCapture(frame), size.width, size.height);
                lastScreenshot_ = path.string();
                std::cout << "saved " << lastScreenshot_ << std::endl;
            } catch (const std::exception& e) {
                lastScreenshot_ = e.what();
                std::cerr << "error: " << e.what() << std::endl;
            }
        }
        frame = (frame + 1) % kFramesInFlight;
        ++frameNumber;

        // Statistics.
        statsWindow_ += frameSeconds;
        ++statsFrames_;
        if (statsWindow_ >= 0.5) {
            stats_.fps = statsFrames_ / statsWindow_;
            stats_.frameMs = 1000.0 * statsWindow_ / statsFrames_;
            stats_.stepsPerSecond = statsSteps_ / statsWindow_;
            stats_.simMsPerStep = statsSteps_ > 0 ? 1000.0 * statsSimSeconds_ / statsSteps_ : 0.0;
            stats_.realTimeFactor = statsSimTime_ / statsWindow_;
            if (profiling_) {
                const mpm::PhaseTimings t = sim_->timings();
                const double n = double(std::max<int64_t>(t.steps, 1));
                stats_.phases = {t.material / n, t.p2g / n, t.grid / n, t.g2p / n, t.integrate / n, t.steps};
                sim_->resetTimings();
            }
            statsWindow_ = 0.0;
            statsFrames_ = 0;
            statsSteps_ = 0;
            statsSimSeconds_ = 0.0;
            statsSimTime_ = 0.0;
        }
    }
    return 0;
}

void ViewerApp::advance(double frameSeconds)
{
    int steps = 0;
    if (stepOnce_) {
        steps = 1;
        stepOnce_ = false;
    } else if (!paused_) {
        if (pacing_ == Pacing::FixedSteps) {
            steps = stepsPerFrame_;
        } else {
            // Run as many steps as the elapsed wall time covers, within a frame budget of
            // about 40 ms; time that does not fit is dropped rather than caught up.
            const double dt = sim_->params().dt;
            accumulator_ += std::min(frameSeconds, 0.1);
            const int budget = std::clamp(int(40.0 / std::max(stats_.simMsPerStep, 1e-3)), 1, 2000);
            steps = std::min(int(accumulator_ / dt), budget);
            accumulator_ -= steps * dt;
            if (accumulator_ > dt) accumulator_ = 0.0;
        }
    }
    if (steps == 0) return;
    const auto start = Clock::now();
    const double t0 = sim_->time();
    for (int i = 0; i < steps; ++i) sim_->step();
    sim_->synchronize();
    statsSimSeconds_ += std::chrono::duration<double>(Clock::now() - start).count();
    statsSteps_ += steps;
    statsSimTime_ += sim_->time() - t0;
}

void ViewerApp::handleInput()
{
    const ImGuiIO& io = ImGui::GetIO();
    if (!io.WantCaptureKeyboard) {
        if (ImGui::IsKeyPressed(ImGuiKey_Space, false)) paused_ = !paused_;
        if (ImGui::IsKeyPressed(ImGuiKey_N) || ImGui::IsKeyPressed(ImGuiKey_RightArrow)) {
            paused_ = true;
            stepOnce_ = true;
        }
        if (ImGui::IsKeyPressed(ImGuiKey_R, false)) loadScene(scenePath_, overrides_);
        if (ImGui::IsKeyPressed(ImGuiKey_F, false)) camera_.reset(sceneAspect());
        if (ImGui::IsKeyPressed(ImGuiKey_C, false)) colorBy_ = ColorBy((int(colorBy_) + 1) % 3);
        if (ImGui::IsKeyPressed(ImGuiKey_H, false)) hideUi_ = !hideUi_;
        if (ImGui::IsKeyPressed(ImGuiKey_P, false)) captureRequested_ = true;
    }
    if (io.WantCaptureMouse) return;
    const float height = float(context_.extent.height);
    if (ImGui::IsMouseDragging(ImGuiMouseButton_Left, 0.0f)) {
        if (sim_->dimension() == 3 && !io.KeyShift)
            camera_.orbit(io.MouseDelta.x, io.MouseDelta.y);
        else
            camera_.pan(io.MouseDelta.x, io.MouseDelta.y, height);
    }
    if (ImGui::IsMouseDragging(ImGuiMouseButton_Right, 0.0f) || ImGui::IsMouseDragging(ImGuiMouseButton_Middle, 0.0f))
        camera_.pan(io.MouseDelta.x, io.MouseDelta.y, height);
    if (io.MouseWheel != 0.0f) camera_.zoom(io.MouseWheel);
}

VkRect2D ViewerApp::sceneRect() const
{
    const uint32_t panel = hideUi_ ? 0u : std::min(uint32_t(panelWidth_), context_.extent.width - 1);
    return {{int32_t(panel), 0}, {context_.extent.width - panel, context_.extent.height}};
}

float ViewerApp::sceneAspect() const
{
    const VkRect2D r = sceneRect();
    return float(r.extent.width) / float(std::max(r.extent.height, 1u));
}

Uniforms ViewerApp::makeUniforms() const
{
    const CameraMatrices m = camera_.matrices(sceneAspect());
    Uniforms u;
    u.viewProj = m.viewProj;
    for (int a = 0; a < 3; ++a) {
        u.right[a] = m.right[a];
        u.up[a] = m.up[a];
    }
    const bool three = sim_->dimension() == 3;
    u.params[0] = radiusCells_ * sim_->params().dx;
    u.params[1] = float(colorBy_ == ColorBy::Material ? ColorMode::Material
                        : colorBy_ == ColorBy::Speed  ? ColorMode::Sequential
                                                      : ColorMode::Diverging);
    u.params[2] = three ? 1.0f : 0.0f;
    if (colorBy_ == ColorBy::Speed) {
        u.range[0] = 0.0f;
        u.range[1] = speedMax_;
    } else {
        u.range[0] = 1.0f;
        u.range[1] = volumeSpan_;
    }
    for (int i = 0; i < 16; ++i) u.palette[i] = packRgba(kCategorical[i % 8]);
    return u;
}

void ViewerApp::drawUi()
{
    const ImGuiViewport* viewport = ImGui::GetMainViewport();
    const float width = 380.0f * ImGui::GetStyle().FontScaleDpi;
    panelWidth_ = width * ImGui::GetIO().DisplayFramebufferScale.x;
    ImGui::SetNextWindowPos(viewport->WorkPos);
    ImGui::SetNextWindowSize({width, viewport->WorkSize.y});
    ImGui::Begin("Simulation", nullptr,
                 ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoCollapse |
                     ImGuiWindowFlags_NoTitleBar);
    ImGui::PushItemWidth(-ImGui::GetContentRegionAvail().x * 0.45f);
    drawSceneSection();
    drawRunSection();
    drawMaterialsSection();
    drawEmittersSection();
    drawViewSection();
    drawPerformanceSection();
    ImGui::PopItemWidth();
    ImGui::End();
}

void ViewerApp::drawSceneSection()
{
    if (!ImGui::CollapsingHeader("Scene", ImGuiTreeNodeFlags_DefaultOpen)) return;
    // Paths relative to the scenes directory, e.g. bench/cantilever_3d.toml.
    const auto display = [&](const std::filesystem::path& p) {
        std::error_code ec;
        const std::filesystem::path rel = std::filesystem::relative(p, options_.scenesDir, ec);
        return (ec || rel.empty() || rel.native()[0] == '.' ? p.filename() : rel).generic_string();
    };
    const std::string current = display(scenePath_);
    if (ImGui::BeginCombo("File", current.c_str())) {
        for (const auto& file : sceneFiles_) {
            const std::string name = display(file);
            if (ImGui::Selectable(name.c_str(), name == current)) loadScene(file, {});
        }
        ImGui::EndCombo();
    }
    if (ImGui::Button("Reload (R)")) loadScene(scenePath_, overrides_);
    if (!overrides_.empty()) {
        ImGui::SameLine();
        ImGui::TextDisabled("%zu override(s)", overrides_.size());
        if (ImGui::IsItemHovered()) {
            std::string all;
            for (const auto& o : overrides_) all += o + "\n";
            ImGui::SetTooltip("%s", all.c_str());
        }
    }
    if (!loadError_.empty()) ImGui::TextColored({0.92f, 0.38f, 0.39f, 1.0f}, "Load failed: %s", loadError_.c_str());

    const mpm::SimParams& p = sim_->params();
    ImGui::TextWrapped("%s", scene_.description.empty() ? scene_.name.c_str() : scene_.description.c_str());
    if (p.dim == 3)
        ImGui::Text("%s, 3D, %d x %d x %d cells, dx %.4g m", mpm::solverName(p.solver), p.cells[0], p.cells[1],
                    p.cells[2], p.dx);
    else
        ImGui::Text("%s, 2D, %d x %d cells, dx %.4g m", mpm::solverName(p.solver), p.cells[0], p.cells[1], p.dx);
    for (const std::string& w : scene_.warnings) ImGui::TextColored({0.82f, 0.56f, 0.02f, 1.0f}, "Warning: %s", w.c_str());
}

void ViewerApp::drawRunSection()
{
    if (!ImGui::CollapsingHeader("Run", ImGuiTreeNodeFlags_DefaultOpen)) return;
    if (ImGui::Button(paused_ ? "Play (Space)" : "Pause (Space)")) paused_ = !paused_;
    ImGui::SameLine();
    if (ImGui::Button("Step (N)")) {
        paused_ = true;
        stepOnce_ = true;
    }
    ImGui::SameLine();
    if (ImGui::Button("Restart")) loadScene(scenePath_, overrides_);

    ImGui::Text("t = %.4f s   step %lld", sim_->time(), static_cast<long long>(sim_->stepCount()));
    ImGui::Text("%d / %d particles", particleCount_, sim_->particleCapacity());

    int pacing = int(pacing_);
    ImGui::RadioButton("Real time", &pacing, int(Pacing::RealTime));
    ImGui::SameLine();
    ImGui::RadioButton("Fixed steps per frame", &pacing, int(Pacing::FixedSteps));
    pacing_ = Pacing(pacing);
    if (pacing_ == Pacing::FixedSteps) ImGui::SliderInt("Steps / frame", &stepsPerFrame_, 1, 200);

    const mpm::SimParams& p = sim_->params();
    float dt = p.dt;
    if (ImGui::InputFloat("dt (s)", &dt, 0.0f, 0.0f, "%.3e", ImGuiInputTextFlags_EnterReturnsTrue) && dt > 0.0f)
        sim_->setDt(dt);
    if (p.solver == mpm::SolverType::Mls) {
        // Explicit stability limit: dx over the fastest elastic wave speed.
        float c = 0.0f;
        for (int i = 0; i < sim_->materialCount(); ++i) c = std::max(c, mpm::elasticWaveSpeed(sim_->material(i)));
        if (c > 0.0f) {
            const float limit = p.dx / c;
            const bool over = p.dt > limit;
            ImGui::TextColored(over ? ImVec4{0.82f, 0.56f, 0.02f, 1.0f} : ImGui::GetStyle().Colors[ImGuiCol_TextDisabled],
                               "%s limit dx/c = %.3e s", over ? "Above the explicit" : "Explicit", limit);
        }
    }
    if (p.solver == mpm::SolverType::Pbmpm) {
        int iterations = p.solverIterations;
        if (ImGui::SliderInt("Iterations", &iterations, 1, 30)) sim_->setSolverIterations(iterations);
    }
    if (p.deterministic) ImGui::TextDisabled("Deterministic transfers");
}

void ViewerApp::drawMaterialsSection()
{
    if (!ImGui::CollapsingHeader("Materials", ImGuiTreeNodeFlags_DefaultOpen)) return;
    const mpm::SolverType solver = sim_->params().solver;
    const bool pb = solver == mpm::SolverType::Pbmpm;
    for (int i = 0; i < sim_->materialCount(); ++i) {
        mpm::MaterialParams& m = sim_->material(i);
        ImGui::PushID(i);
        ImGui::ColorButton("##swatch", toImVec4(kCategorical[i % 8]),
                           ImGuiColorEditFlags_NoTooltip | ImGuiColorEditFlags_NoPicker,
                           {ImGui::GetTextLineHeight(), ImGui::GetTextLineHeight()});
        ImGui::SameLine();
        const std::string name = i < int(scene_.materials.size()) ? scene_.materials[i].name : "material " + std::to_string(i);
        const std::string label = name + " (" + mpm::modelName(m.model) + ")";
        if (ImGui::TreeNodeEx(label.c_str(), ImGuiTreeNodeFlags_DefaultOpen)) {
            ImGui::TextDisabled("density %.0f kg/m^3 (fixed at spawn)", m.density);
            const bool hyperelastic = m.model == mpm::MaterialModel::FixedCorotated ||
                                      m.model == mpm::MaterialModel::NeoHookean ||
                                      (m.model == mpm::MaterialModel::Snow && !pb);
            if (hyperelastic) {
                ImGui::DragFloat("E (Pa)", &m.youngsModulus, m.youngsModulus * 0.01f, 1.0f, 1e9f, "%.3g",
                                 ImGuiSliderFlags_Logarithmic | ImGuiSliderFlags_AlwaysClamp);
                ImGui::SliderFloat("Poisson ratio", &m.poissonRatio, 0.0f, 0.49f, "%.3f");
            }
            if (m.model == mpm::MaterialModel::Water && !pb)
                ImGui::DragFloat("Bulk modulus (Pa)", &m.bulkModulus, m.bulkModulus * 0.01f, 1.0f, 1e9f, "%.3g",
                                 ImGuiSliderFlags_Logarithmic | ImGuiSliderFlags_AlwaysClamp);
            if (m.model == mpm::MaterialModel::Snow) {
                ImGui::SliderFloat("Crit. compression", &m.critCompression, 0.0f, 0.2f, "%.4f");
                ImGui::SliderFloat("Crit. stretch", &m.critStretch, 0.0f, 0.2f, "%.4f");
                ImGui::SliderFloat("Hardening", &m.hardening, 0.0f, 20.0f, "%.2f");
            }
            if (pb) {
                ImGui::SliderFloat("Relaxation", &m.relaxation, 0.1f, 2.0f, "%.2f");
                if (m.model == mpm::MaterialModel::Water) ImGui::SliderFloat("Viscosity", &m.viscosity, 0.0f, 1.0f, "%.3f");
                if (m.model == mpm::MaterialModel::Snow)
                    ImGui::SliderFloat("Max relaxation", &m.maxRelaxation, 0.1f, 4.0f, "%.2f");
                if (m.model == mpm::MaterialModel::Elastic)
                    ImGui::SliderFloat("Elasticity ratio", &m.elasticityRatio, 0.0f, 1.0f, "%.2f");
            }
            ImGui::TreePop();
        }
        ImGui::PopID();
    }
}

void ViewerApp::drawEmittersSection()
{
    if (sim_->emitterCount() == 0) return;
    if (!ImGui::CollapsingHeader("Emitters", ImGuiTreeNodeFlags_DefaultOpen)) return;
    for (int i = 0; i < sim_->emitterCount(); ++i) {
        mpm::EmitterDesc& e = sim_->emitter(i);
        ImGui::PushID(1000 + i);
        ImGui::Checkbox(("Emitter " + std::to_string(i)).c_str(), &e.enabled);
        ImGui::SliderFloat("Speed (m/s)", &e.speed, 0.0f, 10.0f, "%.2f");
        const auto materialName = [&](int m) {
            return m < int(scene_.materials.size()) ? scene_.materials[m].name : std::to_string(m);
        };
        if (ImGui::BeginCombo("Material", materialName(e.material).c_str())) {
            for (int m = 0; m < sim_->materialCount(); ++m)
                if (ImGui::Selectable(materialName(m).c_str(), m == e.material)) e.material = m;
            ImGui::EndCombo();
        }
        ImGui::PopID();
    }
}

void ViewerApp::drawViewSection()
{
    if (!ImGui::CollapsingHeader("View", ImGuiTreeNodeFlags_DefaultOpen)) return;
    int colorBy = int(colorBy_);
    ImGui::Combo("Colour by (C)", &colorBy, "Material\0Speed\0Volume ratio J\0");
    colorBy_ = ColorBy(colorBy);
    if (colorBy_ == ColorBy::Speed) {
        ImGui::SliderFloat("Max speed (m/s)", &speedMax_, 0.1f, 20.0f, "%.2f", ImGuiSliderFlags_Logarithmic);
        char right[32];
        std::snprintf(right, sizeof(right), "%.2g m/s", speedMax_);
        colorBar(viridis, "0", nullptr, right);
    } else if (colorBy_ == ColorBy::VolumeRatio) {
        ImGui::SliderFloat("Span", &volumeSpan_, 0.01f, 1.0f, "%.2f", ImGuiSliderFlags_Logarithmic);
        char left[32], right[32];
        std::snprintf(left, sizeof(left), "%.2f", 1.0f - volumeSpan_);
        std::snprintf(right, sizeof(right), "%.2f", 1.0f + volumeSpan_);
        colorBar(diverging, left, "1", right);
        ImGui::TextDisabled("J of water, det F of solids");
    }
    ImGui::SliderFloat("Radius (cells)", &radiusCells_, 0.05f, 1.0f, "%.2f");
    ImGui::Checkbox("Domain and colliders", &showLines_);
    if (ImGui::Button("Reset camera (F)")) camera_.reset(sceneAspect());
    ImGui::SameLine();
    if (ImGui::Button("Screenshot (P)")) captureRequested_ = true;
    ImGui::SameLine();
    if (ImGui::Button("Hide panel (H)")) hideUi_ = true;
    if (!lastScreenshot_.empty()) ImGui::TextDisabled("%s", lastScreenshot_.c_str());
    ImGui::TextDisabled(sim_->dimension() == 3 ? "Left drag: orbit, right/shift drag: pan, wheel: zoom"
                                               : "Drag: pan, wheel: zoom");
}

void ViewerApp::drawPerformanceSection()
{
    if (!ImGui::CollapsingHeader("Performance", ImGuiTreeNodeFlags_DefaultOpen)) return;
    ImGui::Text("%.0f fps (%.1f ms/frame)", stats_.fps, stats_.frameMs);
    ImGui::Text("%.0f steps/s, %.3f ms/step", stats_.stepsPerSecond, stats_.simMsPerStep);
    ImGui::Text("%.2fx real time", stats_.realTimeFactor);
    if (ImGui::Checkbox("Profile solver phases", &profiling_)) {
        sim_->setProfiling(profiling_);
        sim_->resetTimings();
        stats_.phases = {};
    }
    if (profiling_ && stats_.phases.steps > 0 &&
        ImGui::BeginTable("phases", 2, ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_RowBg)) {
        const mpm::PhaseTimings& t = stats_.phases;
        const std::pair<const char*, double> rows[] = {{"Material", t.material}, {"P2G", t.p2g},
                                                       {"Grid", t.grid},         {"G2P", t.g2p},
                                                       {"Integrate", t.integrate}, {"Total", t.total()}};
        for (const auto& [name, ms] : rows) {
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::TextUnformatted(name);
            ImGui::TableNextColumn();
            ImGui::Text("%.3f ms/step", ms);
        }
        ImGui::EndTable();
    }
}

} // namespace viewer
