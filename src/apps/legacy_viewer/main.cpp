// Legacy OpenGL viewer: runs the hard-coded legacy scene in 2D or 3D and accepts
// parameter changes from the PySide6 launcher (gui/launcher.py) over stdin.
//
// Usage:
//   legacy_viewer [--dim 2|3] [--material 0|1|2] [--emitter] [--no-ball] [--paused]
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

#include "render.h"
#include "scenes/legacyScenes.h"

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
        int m;
        if (ss >> m && m >= 0 && m < sim.materialCount() && sim.emitterCount() > 0) sim.emitter(0).material = m;
    } else if (command == "SET_MAT_SETTINGS") {
        int m;
        mpm::MaterialParams in;
        if (ss >> m >> in.relaxation >> in.viscosity >> in.critCompression >> in.critStretch >> in.hardening >>
            in.elasticityRatio) {
            if (m < 0 || m >= sim.materialCount()) return;
            mpm::MaterialParams& mat = sim.material(m);
            mat.relaxation = in.relaxation;
            mat.viscosity = in.viscosity;
            mat.critCompression = in.critCompression;
            mat.critStretch = in.critStretch;
            mat.hardening = in.hardening;
            mat.elasticityRatio = in.elasticityRatio;
        }
    } else if (command == "SOLVER_IT") {
        int it;
        if (ss >> it && it > 0) sim.setSolverIterations(it);
    }
}

} // namespace

int main(int argc, char* argv[])
{
    mpm::scenes::LegacySceneOptions options;
    ViewerState state;
    int winX = 100, winY = 100;
    float dt = 1e-3f;
    int iterations = 0; // 0: scene default
    bool fromLauncher = argc >= 9 && std::strncmp(argv[1], "--", 2) != 0;

    if (fromLauncher) {
        winX = std::atoi(argv[1]);
        winY = std::atoi(argv[2]);
        options.initialBall = std::atoi(argv[3]) == 1;
        options.emitter = std::atoi(argv[4]) == 1;
        dt = static_cast<float>(std::atof(argv[5]));
        state.paused = std::atoi(argv[6]) == 1;
        options.material = std::atoi(argv[7]);
        iterations = std::atoi(argv[8]);
        if (argc > 9) options.dim = std::atoi(argv[9]);
    } else {
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--dim" && i + 1 < argc) options.dim = std::atoi(argv[++i]);
            else if (a == "--material" && i + 1 < argc) options.material = std::atoi(argv[++i]);
            else if (a == "--emitter") options.emitter = true;
            else if (a == "--no-ball") options.initialBall = false;
            else if (a == "--paused") state.paused = true;
            else {
                std::cerr << "unknown argument: " << a << "\n";
                return 1;
            }
        }
    }
    if (options.dim != 2 && options.dim != 3) {
        std::cerr << "dimension must be 2 or 3\n";
        return 1;
    }

    if (!glfwInit()) {
        std::cerr << "[ERROR] Failed to initialize GLFW" << std::endl;
        return -1;
    }
    const int width = 1080, height = 540;
    GLFWwindow* window = glfwCreateWindow(width, height, "C++/CUDA PB-MPM SIMULATION", nullptr, nullptr);
    if (!window) {
        glfwTerminate();
        return -1;
    }
    glfwSetWindowPos(window, winX, winY);
    glfwMakeContextCurrent(window);

    int exitCode = 0;
    {
        auto sim = mpm::scenes::makeLegacyScene(options);
        sim->setDt(dt > 0.0f ? dt : 1e-3f);
        if (iterations > 0) sim->setSolverIterations(iterations);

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
        const int maxStepsPerFrame = options.dim == 2 ? 100 : 20;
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
