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
    const size_t numParticles = simulation.fluid().size();
    const bool countChanged = !m_pointCloud || m_pointCloud->nPoints() != numParticles;

    const auto positions = simulation.fluid() | std::views::transform(&Particle::position);
    const auto densities = simulation.fluid() | std::views::transform(&Particle::density);
    const auto velocities = simulation.fluid() | std::views::transform(&Particle::velocity);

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

Visualizer::Visualizer(Simulation simulation, std::filesystem::path outputPath, ScenePreset preset)
    : m_simulation(std::move(simulation)), m_preset(preset), m_outputPath(std::move(outputPath)) { }
Visualizer::~Visualizer() = default;
Visualizer::Visualizer(Visualizer &&other) noexcept = default;
Visualizer &Visualizer::operator=(Visualizer &&other) noexcept = default;

void Visualizer::show() {
    init();
    polyscope::show();
}

void Visualizer::init() {
    polyscope::init();
    // Keep the view scale fixed when particles enter or leave the scene.
    polyscope::view::setUpDir(polyscope::UpDir::YUp);
    polyscope::options::groundPlaneHeightMode = polyscope::GroundPlaneHeightMode::Manual;
    polyscope::options::groundPlaneHeight = 0.0;

    updateColliders();
    updatePointCloud();

    std::vector scenes(ScenePresets.begin(), ScenePresets.end());
    size_t selectedScene = 0;
    while (scenes[selectedScene].second != m_preset) ++selectedScene;
    Scalar spacing = m_simulation.parameters.particleSpacing;
    bool running = false;
    bool saveOutput = false;
    std::string saveOutputError;

    int frame = 0;
    Scalar framerate = 30;
    int substeps = 30;

    polyscope::state::userCallback = [=, this, scenes = std::move(scenes)]() mutable {
        auto restart = [&](std::optional<size_t> count) {
            m_simulation.parameters.particleSpacing = spacing;
            m_simulation.scene = setupScene(m_preset, spacing, count);
            m_simulation.init(count);
            polyscope::removeAllStructures();
            m_pointCloud.reset();
            updateColliders();
            updatePointCloud();
            polyscope::view::resetCameraToHomeView();
            running = false;
            saveOutput = false;
            frame = 0;
        };

        const char *sceneName = scenes[selectedScene].first.c_str();
        if (ImGui::BeginCombo("Scene", sceneName)) {
            for (size_t i = 0; i < scenes.size(); i++) {
                const bool isSelected = selectedScene == i;
                if (ImGui::Selectable(scenes[i].first.c_str(), isSelected)) {
                    selectedScene = i;
                    m_preset = scenes[i].second;
                    const size_t count = defaultParticleCount(m_preset);
                    spacing = presetSpacing(m_preset, count);
                    restart(count);
                }

                // Set the initial focus when opening the combo (scrolling + keyboard navigation focus)
                if (isSelected)
                    ImGui::SetItemDefaultFocus();
            }
            ImGui::EndCombo();
        }
        ImGui::SliderFloat("Particle Spacing", &spacing, 0.01f, 0.3f);
        if (ImGui::Button("Restart with spacing")) restart(std::nullopt);

        ImGui::Separator();

        ImGui::Checkbox("Run", &running);
        const bool singleStep = ImGui::Button("Step");
        if (ImGui::Checkbox("Save Output", &saveOutput) && saveOutput) {
            try {
                writeScene(m_outputPath, m_simulation, m_preset);
                writeFrame(m_outputPath, frame, m_simulation.time, m_simulation.fluid());
                saveOutputError.clear();
            } catch (const std::exception &e) {
                saveOutput = false;
                saveOutputError = e.what();
            }
        }
        if (!saveOutputError.empty()) {
            ImGui::TextWrapped("%s", saveOutputError.c_str());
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

        ImGui::Text("Fluid: %zu   Boundary: %zu", m_simulation.fluid().size(), m_simulation.boundary.size());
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
        m_simulation.advanceTo(m_simulation.time + dt, substepDt);
        ++frame;

        updatePointCloud();

        if (saveOutput) {
            try {
                writeFrame(m_outputPath, frame, m_simulation.time, m_simulation.fluid());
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

void Visualizer::updateColliders() {
    for (size_t i = 0; i < m_simulation.scene.colliders.size(); ++i) {
        const Collider &collider = m_simulation.scene.colliders[i];
        auto *mesh = polyscope::registerSurfaceMesh("collider_" + std::to_string(i), collider.mesh.vertices, collider.mesh.faces);
        mesh->setTransform(glm::make_mat4x4(collider.transform.data()));
    }
}
