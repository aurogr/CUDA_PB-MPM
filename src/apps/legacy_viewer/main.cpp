// Legacy OpenGL viewer: runs a scene file in real time and accepts parameter changes from
// the PySide6 launcher (gui/launcher.py) over stdin.
//
// Usage:
//   legacy_viewer [scene.toml] [--set key=value]... [--paused]
//   legacy_viewer --dim 2|3 ...          (scenes/legacy_<dim>d.toml)
//   legacy_viewer winX winY initBall emitter dt paused material iterations [dim]   (launcher)

#include <GL/glew.h>
#include <GLFW/glfw3.h>

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "render.h"
#include "scene/scene.h"

#ifndef MPM_SCENES_DIR
#define MPM_SCENES_DIR "scenes"
#endif

namespace {

// Lines read from stdin by a background thread and applied on the main thread between
// frames, so the simulation is never modified concurrently.
class CommandQueue {
public:
    void push(std::string line)
    {
        std::lock_guard lock(mutex_);
        lines_.push_back(std::move(line));
    }
    bool pop(std::string& line)
    {
        std::lock_guard lock(mutex_);
        if (lines_.empty()) return false;
        line = std::move(lines_.front());
        lines_.pop_front();
        return true;
    }

private:
    std::mutex mutex_;
    std::deque<std::string> lines_;
};

void startStdinReader(CommandQueue& queue)
{
    std::thread([&queue] {
        std::cout << "[C++ Engine] Command listener thread started." << std::endl;
        std::string line;
        while (std::getline(std::cin, line))
            if (!line.empty()) queue.push(line);
        std::cout << "[C++ Engine] Stdin stream closed." << std::endl;
    }).detach();
}

struct ViewerState {
    bool paused = false;
};

// The launcher identifies materials by model (0 water, 1 snow, 2 elastic).
const char* launcherMaterialName(int id) { return id == 0 ? "water" : id == 1 ? "snow" : "elastic"; }

int firstMaterialWithModel(const mpm::Simulation& sim, int model)
{
    for (int i = 0; i < sim.materialCount(); ++i)
        if (static_cast<int>(sim.material(i).model) == model) return i;
    return -1;
}

void applyCommand(const std::string& line, mpm::Simulation& sim, ViewerState& state)
{
    std::istringstream ss(line);
    std::string command;
    ss >> command;
    if (command == "DT") {
        float dt;
        if (ss >> dt && dt > 0.0f) sim.setDt(dt);
    } else if (command == "PAUSE") {
        int v;
        if (ss >> v) state.paused = v != 0;
    } else if (command == "MID_SIM") {
        int v;
        if (ss >> v && sim.emitterCount() > 0) sim.emitter(0).enabled = v != 0;
    } else if (command == "MATERIAL_TYPE") {
        int model;
        if (ss >> model && sim.emitterCount() > 0) {
            int m = firstMaterialWithModel(sim, model);
            if (m >= 0) sim.emitter(0).material = m;
        }
    } else if (command == "SET_MAT_SETTINGS") {
        int model;
        mpm::MaterialParams in;
        if (ss >> model >> in.relaxation >> in.viscosity >> in.critCompression >> in.critStretch >> in.hardening >>
            in.elasticityRatio) {
            for (int i = 0; i < sim.materialCount(); ++i) {
                mpm::MaterialParams& mat = sim.material(i);
                if (static_cast<int>(mat.model) != model) continue;
                mat.relaxation = in.relaxation;
                mat.viscosity = in.viscosity;
                mat.critCompression = in.critCompression;
                mat.critStretch = in.critStretch;
                mat.hardening = in.hardening;
                mat.elasticityRatio = in.elasticityRatio;
            }
        }
    } else if (command == "SOLVER_IT") {
        int it;
        if (ss >> it && it > 0) sim.setSolverIterations(it);
    }
}

} // namespace

int main(int argc, char* argv[])
{
    ViewerState state;
    int winX = 100, winY = 100;
    int dim = 3;
    std::string scenePath;
    std::vector<std::string> overrides;
    const bool fromLauncher = argc >= 9 && std::strncmp(argv[1], "--", 2) != 0;

    if (fromLauncher) {
        // Positional arguments from gui/launcher.py, mapped onto the legacy scenes.
        winX = std::atoi(argv[1]);
        winY = std::atoi(argv[2]);
        const bool ball = std::atoi(argv[3]) == 1;
        const bool emitter = std::atoi(argv[4]) == 1;
        const double dt = std::atof(argv[5]);
        state.paused = std::atoi(argv[6]) == 1;
        const std::string material = launcherMaterialName(std::atoi(argv[7]));
        const int iterations = std::atoi(argv[8]);
        if (argc > 9) dim = std::atoi(argv[9]);
        overrides = {"bodies.0.enabled=" + std::string(ball ? "true" : "false"),
                     "emitters.0.enabled=" + std::string(emitter ? "true" : "false"),
                     "bodies.0.material=" + material,
                     "emitters.0.material=" + material};
        if (dt > 0.0) overrides.push_back("simulation.dt=" + std::to_string(dt));
        if (iterations > 0) overrides.push_back("solver.iterations=" + std::to_string(iterations));
    } else {
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--dim" && i + 1 < argc) dim = std::atoi(argv[++i]);
            else if ((a == "--set" || a == "-s") && i + 1 < argc) overrides.push_back(argv[++i]);
            else if (a == "--paused") state.paused = true;
            else if (!a.empty() && a[0] != '-' && scenePath.empty()) scenePath = a;
            else {
                std::cerr << "unknown argument: " << a << "\n";
                return 1;
            }
        }
    }
    if (scenePath.empty()) {
        if (dim != 2 && dim != 3) {
            std::cerr << "dimension must be 2 or 3\n";
            return 1;
        }
        scenePath = std::string(MPM_SCENES_DIR) + "/legacy_" + std::to_string(dim) + "d.toml";
    }

    mpm::scene::SceneDesc scene;
    try {
        scene = mpm::scene::loadScene(scenePath, overrides);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 2;
    }

    if (!glfwInit()) {
        std::cerr << "[ERROR] Failed to initialize GLFW" << std::endl;
        return -1;
    }
    const int width = 1080, height = 540;
    const std::string title = std::string(mpm::solverName(scene.sim.solver)) + ": " + scene.name;
    GLFWwindow* window = glfwCreateWindow(width, height, title.c_str(), nullptr, nullptr);
    if (!window) {
        glfwTerminate();
        return -1;
    }
    glfwSetWindowPos(window, winX, winY);
    glfwMakeContextCurrent(window);

    int exitCode = 0;
    {
        auto sim = mpm::scene::buildSimulation(scene);

        GLRenderer renderer;
        renderer.initialize(*sim);
        int fbw, fbh;
        glfwGetFramebufferSize(window, &fbw, &fbh);
        renderer.resize(fbw, fbh);
        glfwSetWindowUserPointer(window, &renderer);
        glfwSetFramebufferSizeCallback(window, [](GLFWwindow* w, int fw, int fh) {
            static_cast<GLRenderer*>(glfwGetWindowUserPointer(w))->resize(fw, fh);
        });

        // Static: the detached reader thread may outlive this scope.
        static CommandQueue commands;
        if (fromLauncher) startStdinReader(commands);

        // Real-time pacing: run as many fixed steps as fit in the elapsed wall time.
        const int maxStepsPerFrame = sim->dimension() == 2 ? 100 : 20;
        double accumulator = 0.0;
        float statsTimer = 0.0f;
        auto previous = std::chrono::steady_clock::now();

        while (!glfwWindowShouldClose(window)) {
            std::string line;
            while (commands.pop(line)) applyCommand(line, *sim, state);

            auto now = std::chrono::steady_clock::now();
            float frameDt = std::chrono::duration<float>(now - previous).count();
            previous = now;

            if (!state.paused) {
                accumulator += std::min(frameDt, 0.1f);
                const double stepDt = sim->params().dt;
                int steps = static_cast<int>(accumulator / stepDt);
                if (steps > maxStepsPerFrame) steps = maxStepsPerFrame;
                accumulator -= steps * stepDt;
                if (accumulator > stepDt) accumulator = 0.0; // dropped time is not caught up
                for (int i = 0; i < steps; ++i) sim->step();
            }

            renderer.render(*sim);
            glfwSwapBuffers(window);
            glfwPollEvents();

            statsTimer += frameDt;
            if (statsTimer >= 0.5f) {
                float fps = frameDt > 0.0f ? 1.0f / frameDt : 0.0f;
                std::cout << "STATS " << fps << " " << sim->particleCount() << std::endl;
                statsTimer = 0.0f;
            }
        }
        renderer.release();
    }

    glfwDestroyWindow(window);
    glfwTerminate();
    return exitCode;
}
