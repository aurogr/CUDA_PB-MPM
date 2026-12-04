// mpm_run: runs a scene headless and writes metrics, optional particle snapshots and a
// manifest describing the run.
//
//   mpm_run scenes/elastic_drop_3d.toml -o runs/drop --set solver.iterations=10
//
// Output directory:
//   manifest.json   scene, overrides, git revision, GPU, CUDA versions, timings, status
//                   ("completed", or "diverged" when values became NaN/infinite: exit code 3)
//   scene.toml      the scene after overrides (rerun with: mpm_run <dir>/scene.toml)
//   metrics.csv     energies, momenta, bounds, volume ratios and per-phase timings over time
//   snapshots/      particles as PLY every output.snapshot_interval seconds

#include <CLI/CLI.hpp>
#include <nlohmann/json.hpp>

#include <chrono>
#include <cmath>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>

#include "core/device.h"
#include "io/buildInfo.h"
#include "io/metrics.h"
#include "io/ply.h"
#include "scene/scene.h"

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

namespace {

std::string timestamp(const char* format)
{
    std::time_t now = std::time(nullptr);
    std::tm tm{};
#ifdef _WIN32
    localtime_s(&tm, &now);
#else
    localtime_r(&now, &tm);
#endif
    std::ostringstream ss;
    ss << std::put_time(&tm, format);
    return ss.str();
}

void writeJson(const fs::path& path, const nlohmann::json& j)
{
    std::ofstream out(path);
    out << j.dump(2) << '\n';
}

// Float parameters as the shortest decimal that round-trips to the same float
// (0.001f instead of 0.0010000000474974513).
double floatForJson(float v)
{
    std::ostringstream s;
    s << std::setprecision(9) << v;
    double d = std::stod(s.str());
    for (int digits = 1; digits <= 9; ++digits) {
        std::ostringstream t;
        t << std::setprecision(digits) << v;
        if (static_cast<float>(std::stod(t.str())) == v) return std::stod(t.str());
    }
    return d;
}

double msSince(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

} // namespace

int main(int argc, char** argv)
{
    CLI::App app{"Runs an MPM scene headless and records metrics."};
    std::string scenePath;
    std::string outDir;
    std::vector<std::string> overrides;
    double endTime = 0.0, metricsInterval = -1.0, snapshotInterval = -1.0;
    bool deterministic = false, noProfile = false, quiet = false;
    app.add_option("scene", scenePath, "Scene file (.toml)")->required()->check(CLI::ExistingFile);
    app.add_option("-o,--out", outDir, "Output directory (default: runs/<scene>_<timestamp>)");
    app.add_option("-s,--set", overrides, "Override a scene value, e.g. --set solver.iterations=8")->take_all();
    app.add_option("--end-time", endTime, "Shorthand for --set output.end_time=<s>");
    app.add_option("--metrics-interval", metricsInterval, "Shorthand for --set output.metrics_interval=<s>");
    app.add_option("--snapshot-interval", snapshotInterval, "Shorthand for --set output.snapshot_interval=<s>");
    app.add_flag("--deterministic", deterministic, "Shorthand for --set simulation.deterministic=true");
    app.add_flag("--no-profile", noProfile, "Do not time solver phases on the GPU");
    app.add_flag("-q,--quiet", quiet, "No progress output");
    CLI11_PARSE(app, argc, argv);

    auto num = [](double v) {
        std::ostringstream s;
        s << std::setprecision(17) << v;
        return s.str();
    };
    if (endTime > 0.0) overrides.push_back("output.end_time=" + num(endTime));
    if (metricsInterval >= 0.0) overrides.push_back("output.metrics_interval=" + num(metricsInterval));
    if (snapshotInterval >= 0.0) overrides.push_back("output.snapshot_interval=" + num(snapshotInterval));
    if (deterministic) overrides.push_back("simulation.deterministic=true");

    mpm::scene::SceneDesc scene;
    try {
        scene = mpm::scene::loadScene(scenePath, overrides);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        return 2;
    }
    scene.sim.profile = !noProfile;
    // Printed even with --quiet: a warning can invalidate the run.
    for (const std::string& w : scene.warnings) std::cerr << "[mpm_run] warning: " << w << '\n';

    fs::path out = outDir.empty() ? fs::path("runs") / (scene.name + "_" + timestamp("%Y%m%d-%H%M%S")) : fs::path(outDir);
    fs::create_directories(out);
    {
        std::ofstream sceneOut(out / "scene.toml");
        sceneOut << scene.resolvedToml << '\n';
    }

    const mpm::DeviceInfo device = mpm::queryDevice();
    const mpm::SimParams& sp = scene.sim;
    nlohmann::json manifest = {
        {"scene", {{"name", scene.name}, {"path", fs::absolute(scenePath).string()}, {"overrides", overrides}}},
        {"build", {{"git", mpm::io::gitRevision()}}},
        {"device",
         {{"name", device.name},
          {"compute_capability", std::to_string(device.computeMajor) + "." + std::to_string(device.computeMinor)},
          {"cuda_runtime", mpm::cudaVersionString(device.runtimeVersion)},
          {"cuda_driver", mpm::cudaVersionString(device.driverVersion)},
          {"memory_mb", device.memoryBytes / (1024 * 1024)}}},
        {"simulation",
         {{"dim", sp.dim},
          {"solver", mpm::solverName(sp.solver)},
          {"dt", floatForJson(sp.dt)},
          {"explicit_cfl", floatForJson(scene.explicitCfl)},
          {"dx", floatForJson(sp.dx)},
          {"iterations", sp.solverIterations},
          {"deterministic", sp.deterministic},
          {"profile", sp.profile},
          {"end_time", scene.output.endTime}}},
        {"warnings", scene.warnings},
        {"started", timestamp("%Y-%m-%dT%H:%M:%S")},
        {"status", "running"},
    };
    writeJson(out / "manifest.json", manifest);

    std::unique_ptr<mpm::Simulation> sim;
    try {
        sim = mpm::scene::buildSimulation(scene);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        return 2;
    }
    std::vector<mpm::MaterialParams> materials;
    for (const auto& m : scene.materials) materials.push_back(m.params);

    // Probes select their particles in the initial state.
    std::vector<std::vector<int>> probeIndices;
    std::vector<std::string> probeNames;
    if (!scene.probes.empty()) {
        mpm::ParticleSnapshot initial;
        sim->download(initial, mpm::SnapshotFields::Kinematics);
        nlohmann::json probes = nlohmann::json::object();
        for (const auto& p : scene.probes) {
            probeIndices.push_back(mpm::scene::probeParticles(p, initial, sp.dim));
            probeNames.push_back(p.name);
            if (probeIndices.back().empty()) {
                std::cerr << "error: probe '" << p.name << "' contains no particles\n";
                return 2;
            }
            probes[p.name] = {{"particles", probeIndices.back().size()}};
        }
        manifest["probes"] = probes;
    }

    const double dt = sp.dt;
    const int64_t totalSteps = static_cast<int64_t>(std::llround(scene.output.endTime / dt));
    auto every = [dt](double interval) -> int64_t {
        return interval <= 0.0 ? 0 : std::max<int64_t>(1, std::llround(interval / dt));
    };
    const int64_t metricsEvery = scene.output.metricsInterval <= 0.0 ? 1 : every(scene.output.metricsInterval);
    const int64_t snapshotEvery = every(scene.output.snapshotInterval);
    if (snapshotEvery) fs::create_directories(out / "snapshots");

    mpm::io::MetricsWriter metrics((out / "metrics.csv").string(), probeNames);
    mpm::ParticleSnapshot snapshot;
    bool diverged = false;
    auto record = [&](int64_t step, const mpm::io::IntervalTiming& timing) {
        const bool doMetrics = step % metricsEvery == 0 || step == totalSteps;
        const bool doSnapshot = snapshotEvery && step % snapshotEvery == 0;
        if (!doMetrics && !doSnapshot) return;
        sim->download(snapshot, mpm::SnapshotFields::All);
        if (doMetrics) {
            mpm::io::Metrics m = mpm::io::computeMetrics(snapshot, sp, materials, sim->time(), step);
            for (const auto& indices : probeIndices) m.probes.push_back(mpm::io::meanPosition(snapshot, indices));
            metrics.write(m, timing);
            diverged = !mpm::io::isFinite(m);
        }
        if (doSnapshot) {
            std::ostringstream name;
            name << "frame_" << std::setw(6) << std::setfill('0') << step / snapshotEvery << ".ply";
            mpm::io::writePly((out / "snapshots" / name.str()).string(), snapshot,
                              mpm::io::volumeRatios(snapshot, sp.dim, materials));
        }
    };

    if (!quiet)
        std::cerr << "[mpm_run] " << scene.name << ": " << sim->particleCount() << " particles, " << totalSteps
                  << " steps, " << device.name << "\n[mpm_run] output: " << out.string() << "\n";

    record(0, {});
    const auto runStart = Clock::now();
    double steppingMs = 0.0;
    mpm::io::IntervalTiming interval;
    auto intervalStart = Clock::now();
    auto lastProgress = Clock::now();
    sim->resetTimings();

    for (int64_t step = 1; step <= totalSteps; ++step) {
        sim->step();
        ++interval.steps;
        const bool boundary =
            step % metricsEvery == 0 || (snapshotEvery && step % snapshotEvery == 0) || step == totalSteps;
        if (!boundary) continue;

        // Close the timing interval before any output work.
        sim->synchronize();
        interval.wallMs = msSince(intervalStart);
        interval.gpu = sim->timings();
        steppingMs += interval.wallMs;
        record(step, interval);
        interval = {};
        sim->resetTimings();
        if (diverged) {
            std::cerr << "[mpm_run] diverged at t = " << sim->time() << " s (step " << step << ")\n";
            manifest["diverged_at"] = {{"time", sim->time()}, {"step", step}};
            break;
        }

        if (!quiet && std::chrono::duration<double>(Clock::now() - lastProgress).count() > 2.0) {
            lastProgress = Clock::now();
            std::cerr << "[mpm_run] t = " << std::fixed << std::setprecision(3) << sim->time() << " / "
                      << scene.output.endTime << " s, " << sim->particleCount() << " particles, "
                      << std::setprecision(2) << steppingMs / step << " ms/step\n";
            std::cerr.unsetf(std::ios::floatfield);
        }
        intervalStart = Clock::now();
    }

    const double wallSeconds = msSince(runStart) / 1000.0;
    const int64_t stepsDone = sim->stepCount();
    manifest["status"] = diverged ? "diverged" : "completed";
    manifest["finished"] = timestamp("%Y-%m-%dT%H:%M:%S");
    manifest["result"] = {{"steps", stepsDone},
                          {"particles", sim->particleCount()},
                          {"wall_seconds", wallSeconds},
                          {"stepping_ms_per_step", stepsDone ? steppingMs / stepsDone : 0.0}};
    writeJson(out / "manifest.json", manifest);
    if (!quiet)
        std::cerr << "[mpm_run] done in " << std::setprecision(3) << wallSeconds << " s ("
                  << (stepsDone ? steppingMs / stepsDone : 0.0) << " ms/step stepping)\n";
    return diverged ? 3 : 0;
}
