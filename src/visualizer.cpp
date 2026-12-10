#include "visualizer.h"

#include <ranges>

#include <polyscope/point_cloud.h>
#include <polyscope/polyscope.h>
#include <polyscope/surface_mesh.h>

#include "scene_preset.h"
#include "vtk.h"

class PointCloud {
  public:
    void update(const Simulation &simulation);

  private:
    polyscope::PointCloud *m_pointCloud = nullptr;
    polyscope::PointCloudScalarQuantity *m_density = nullptr;
    polyscope::PointCloudVectorQuantity *m_velocity = nullptr;
};

void PointCloud::update(const Simulation &simulation) {
    const size_t numParticles = simulation.particles.size();
    const bool countChanged = !m_pointCloud || m_pointCloud->nPoints() != numParticles;

    const auto positions = simulation.particles | std::views::transform(&Particle::position);
    const auto densities = simulation.particles | std::views::transform(&Particle::density);
    const auto velocities = simulation.particles | std::views::transform(&Particle::velocity);

    if (countChanged) {
        // Polyscope needs a new point cloud when the number of points changes.
        m_pointCloud = polyscope::registerPointCloud("particles", positions);
        m_pointCloud->setPointRadius(simulation.parameters.particleSpacing / 2, false);

        m_density = m_pointCloud->addScalarQuantity("density (kg/m^3)", densities);
        m_density->setMapRange({ 0.0, 1.2 * simulation.parameters.restDensity });
        m_density->setColorMap("viridis");
        m_density->setEnabled(true);

        m_velocity = m_pointCloud->addVectorQuantity("velocity (m/s)", velocities);
        m_velocity->setVectorLengthScale(0.1, false);
        m_velocity->setEnabled(true);
    } else {
        m_pointCloud->updatePointPositions(positions);
        m_density->updateData(densities);
        m_velocity->updateData(velocities);
    }
}

Visualizer::Visualizer(Simulation simulation, std::filesystem::path outputPath)
    : m_simulation(std::move(simulation)), m_outputPath(std::move(outputPath)) { }
Visualizer::~Visualizer() = default;
Visualizer::Visualizer(Visualizer &&other) noexcept = default;
Visualizer &Visualizer::operator=(Visualizer &&other) noexcept = default;

void Visualizer::show() {
    init();
    polyscope::show();
}

void Visualizer::init() {
    m_simulation.init();

    polyscope::init();
    // Keep the view scale fixed when particles enter or leave the scene.
    polyscope::view::setUpDir(polyscope::UpDir::YUp);
    polyscope::options::groundPlaneHeightMode = polyscope::GroundPlaneHeightMode::Manual;
    polyscope::options::groundPlaneHeight = 0.0;

    for (size_t i = 0; i < m_simulation.scene.colliders.size(); ++i) {
        const Collider &collider = m_simulation.scene.colliders[i];
        std::string name = std::format("collider_{}", i);
        polyscope::SurfaceMesh *mesh =
            polyscope::registerSurfaceMesh("collider", collider.mesh.vertices, collider.mesh.faces);
        const glm::mat4x4 glmTransform = glm::make_mat4x4(collider.transform.data());
        mesh->setTransform(glmTransform);
    }

    updatePointCloud();

    std::vector scenes(ScenePresets.begin(), ScenePresets.end());
    size_t selectedScene = 0;
    bool running = false;
    bool saveOutput = false;
    std::string saveOutputError;

    int frame = 0;
    Scalar framerate = 30;
    int substeps = 30;

    polyscope::state::userCallback = [=, this, scenes = std::move(scenes)]() mutable {
        constexpr auto setupSimulation = [](Simulation &simulation, const ScenePreset preset) {
            simulation.scene = setupScene(preset);
            simulation.init();
        };

        const char *sceneName = scenes[selectedScene].first.c_str();
        if (ImGui::BeginCombo("Scene", sceneName)) {
            for (size_t i = 0; i < scenes.size(); i++) {
                const bool isSelected = selectedScene == i;
                if (ImGui::Selectable(scenes[i].first.c_str(), isSelected)) {
                    selectedScene = i;
                    setupSimulation(m_simulation, scenes[selectedScene].second);
                    updatePointCloud();
                    running = false;
                    frame = 0;
                }

                // Set the initial focus when opening the combo (scrolling + keyboard navigation focus)
                if (isSelected)
                    ImGui::SetItemDefaultFocus();
            }
            ImGui::EndCombo();
        }
        // ImGui::SliderInt("Max Particles Per Step", &
        ImGui::SliderFloat("Particle Spacing", &m_simulation.parameters.particleSpacing, 0.001, 0.2);

        ImGui::Separator();

        ImGui::Checkbox("Run", &running);
        const bool singleStep = ImGui::Button("Step");
        ImGui::Checkbox("Save Output", &saveOutput);
        if (!saveOutputError.empty()) {
            ImGui::Text("Failed to save to %ls with error: %s", m_outputPath.c_str(), saveOutputError.c_str());
        }

        ImGui::Separator();

        ImGui::Text("Frame: %i", frame);
        ImGui::Text("Simulation time: %.3f s", m_simulation.time);

        ImGui::SliderFloat("Framerate", &framerate, 24, 60);
        ImGui::SliderInt("Substeps", &substeps, 1, 50);

        int maxIterations = m_simulation.parameters.maxIterations;
        ImGui::SliderInt("Max Iterations", &maxIterations, 20, 200);
        m_simulation.parameters.maxIterations = maxIterations;

        constexpr ImGuiSliderFlags flags = ImGuiSliderFlags_Logarithmic | ImGuiSliderFlags_NoRoundToFormat;
        ImGui::SliderFloat("Density Tolerance", &m_simulation.parameters.densityTolerance, 0, 0.01, "%.3f", flags);
        ImGui::SliderFloat(
            "Divergence Tolerance",
            &m_simulation.parameters.divergenceTolerance,
            0,
            0.01,
            "%.3f",
            flags
        );

        ImGui::Separator();

        ImGui::Text("Particles: %zu", m_simulation.particles.size());
        ImGui::Text(
            "Density: %d iterations, %.4f%% error",
            m_simulation.densityInfo.iterations,
            100.0 * m_simulation.densityInfo.error
        );
        ImGui::Text(
            "Divergence: %d iterations, %.5f /s error",
            m_simulation.divergenceInfo.iterations,
            m_simulation.divergenceInfo.error
        );
        if (m_simulation.densityInfo.error > m_simulation.parameters.densityTolerance ||
            m_simulation.divergenceInfo.error > m_simulation.parameters.divergenceTolerance)
            ImGui::TextUnformatted("Iteration limit reached; residual exceeds tolerance.");
        if (!running && !singleStep)
            return;

        const Scalar dt = 1 / framerate;
        const Scalar substepDt = dt / substeps;
        for (int s = 0; s < substeps; ++s) {
            m_simulation.step(substepDt);
        }
        ++frame;

        updatePointCloud();

        if (saveOutput) {
            try {
                writeFrame(m_outputPath, frame, m_simulation.time, m_simulation.particles);
            } catch (const std::exception &e) {
                saveOutput = false;
                saveOutputError = e.what();
            }
        }
    };
}

void Visualizer::updatePointCloud() {
    if (!m_pointCloud) {
        m_pointCloud = std::make_unique<PointCloud>();
    }
    m_pointCloud->update(m_simulation);
}