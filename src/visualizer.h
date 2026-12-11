#pragma once
#include "scene_preset.h"
#include "simulation.h"

class PointCloud;

class Visualizer {
  public:
    explicit Visualizer(Simulation simulation, std::filesystem::path outputPath, ScenePreset preset);
    ~Visualizer();

    Visualizer(const Visualizer &other) = delete;
    Visualizer(Visualizer &&other) noexcept;
    Visualizer &operator=(const Visualizer &other) = delete;
    Visualizer &operator=(Visualizer &&other) noexcept;

    void show();

  private:
    void init();
    void updatePointCloud();
    void updateColliders();

    Simulation m_simulation;
    ScenePreset m_preset;
    std::unique_ptr<PointCloud> m_pointCloud;
    std::filesystem::path m_outputPath;
};
