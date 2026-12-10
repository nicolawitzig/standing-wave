#pragma once
#include "common.h"
#include "simulation.h"

class PointCloud;

class Visualizer {
  public:
    explicit Visualizer(Simulation simulation, std::filesystem::path outputPath);
    ~Visualizer();

    Visualizer(const Visualizer &other) = delete;
    Visualizer(Visualizer &&other) noexcept;
    Visualizer &operator=(const Visualizer &other) = delete;
    Visualizer &operator=(Visualizer &&other) noexcept;

    void show();

  private:
    void init();
    void updatePointCloud();

    Simulation m_simulation;
    std::unique_ptr<PointCloud> m_pointCloud;
    std::filesystem::path m_outputPath;
};
