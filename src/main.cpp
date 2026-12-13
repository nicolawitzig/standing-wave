#include <CLI/CLI.hpp>
#include <chrono>
#include <iomanip>
#include <iostream>

#include "scene_preset.h"
#include "visualizer.h"
#include "vtk.h"

static void showProgress(size_t done, size_t total, std::chrono::duration<double> perFrame) {
    const size_t percent = 100 * done / total;
    const size_t filled = percent / 4;
    std::cout << '\r' << '[' << std::string(filled, '=') << std::string(25 - filled, ' ') << "] "
              << std::setw(3) << percent << "%  " << done << '/' << total << " frames  ETA ";
    if (done == 1 && done < total)
        std::cout << "--:--:--";
    else
        std::cout << std::chrono::hh_mm_ss(std::chrono::ceil<std::chrono::seconds>(perFrame * (total - done)));
    if (done == total) std::cout << '\n';
    std::cout << std::flush;
}

int main(int argc, char **argv) {
    CLI::App app("DFSPH standing-wave simulator");
    std::string sceneName = "cube";
    size_t count = 0, frames = 250;
    std::filesystem::path output = "output";
    bool write = false;
    Simulation simulation;
    auto &params = simulation.parameters;
    Scalar radius = 0;
    app.add_option("scene,-s,--scene", sceneName)->check(CLI::IsMember({"cube", "waterfall", "wintiwelle", "wave"}));
    auto *countOption = app.add_option("count", count, "Initial fluid particle count")->check(CLI::PositiveNumber);
    app.add_option("output,-o,--output", output);
    app.add_option("frames,--frames", frames)->check(CLI::PositiveNumber);
    app.add_flag("--write", write, "Export frames without opening the viewer");
    auto *spacing = app.add_option("-p,--particle_spacing", params.particleSpacing)->check(CLI::PositiveNumber);
    spacing->excludes(countOption);
    app.add_option("-d,--density", params.restDensity)->check(CLI::PositiveNumber);
    app.add_option("-v,--viscosity", params.viscosity)->check(CLI::NonNegativeNumber);
    app.add_option("-r,--kernel_radius", radius)->check(CLI::PositiveNumber);
    CLI11_PARSE(app, argc, argv);

    const ScenePreset preset = ScenePresets.at(sceneName == "wave" ? "wintiwelle" : sceneName);
    std::optional<size_t> initialCount;
    if (!spacing->count()) {
        initialCount = count ? count : defaultParticleCount(preset);
        params.particleSpacing = presetSpacing(preset, *initialCount);
    }
    if (radius > 0) params.kernelRadiusFactor = radius / params.particleSpacing;
    try {
        if (write) std::cerr << "Initializing particles and sampling walls...\n";
        simulation.scene = setupScene(preset, params.particleSpacing, initialCount);
        simulation.init(initialCount);
        if (write) {
            writeScene(output, simulation, preset);
            std::chrono::duration<double> perFrame{};
            for (size_t frame = 0; frame < frames; ++frame) {
                const auto start = std::chrono::steady_clock::now();
                simulation.advanceTo(frame / 50.0, 0.001f);
                writeFrame(output, frame, simulation.time, simulation.fluid());
                // Frame zero only saves the initial state. Favor recent timings as the fluid count changes.
                const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
                if (frame > 0) perFrame = frame == 1 ? elapsed : 0.9 * perFrame + 0.1 * elapsed;
                showProgress(frame + 1, frames, perFrame);
            }
        } else {
            Visualizer(std::move(simulation), output, preset).show();
        }
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
