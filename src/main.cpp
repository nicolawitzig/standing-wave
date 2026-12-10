#include <CLI/CLI.hpp>

#include "common.h"
#include "scene.h"
#include "scene_preset.h"
#include "simulation.h"
#include "visualizer.h"

int parseArgs(int argc, char *argv[], std::optional<Visualizer> &visualizer) {
    CLI::App app("A simple SPH fluid simulator", "standing_wave");

    std::filesystem::path outputPath = "./output";
    app.add_option("-o,--output", outputPath, "The path to the output folder");

    ScenePreset scene = ScenePreset::Cube;
    app.add_option("-s,--scene", scene, "The scene preset to run a simulation of.");

    Simulation simulation;
    SimulationParameters &params = simulation.parameters;
    app.add_option(
        "-p,--particle_spacing",
        params.particleSpacing,
        "The spacing between particles in the fluid simulation."
    );
    app.add_option("-d,--density", params.restDensity, "The density of the fluid.");
    app.add_option("-v,--viscosity", params.viscosity, "The viscosity of the fluid.");
    app.add_option("-r,--kernel_radius", params.viscosity, "The kernel support radius.");

    CLI11_PARSE(app, argc, argv)

    simulation.scene = setupScene(scene);
    visualizer = Visualizer(std::move(simulation), std::move(outputPath));
    return 0;
}

int main(const int argc, char *argv[]) {
    std::optional<Visualizer> visualizer;
    if (const int e = parseArgs(argc, argv, visualizer)) {
        return e;
    }
    visualizer->show();
}