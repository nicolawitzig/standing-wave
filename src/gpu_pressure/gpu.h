#pragma once

#include "device.h"
#include "simulation.h"
#include <array>
#include <cstdint>

class GpuPressure {
  public:
    GpuPressure();
    void invalidateGeometry() {
        m_geometryValid = false;
    }
    bool solve(
        std::vector<Particle> &particles,
        Scalar h,
        Scalar dt,
        Scalar restDensity,
        bool densitySolve,
        Scalar tolerance,
        int limit,
        SolverInfo &info
    );

  private:
    void prepare(const std::vector<Particle> &particles, Scalar restDensity);
    std::unique_ptr<ComputeDevice> m_device;
    bool m_required = false;
    bool m_geometryValid = false;
    using Float4 = std::array<float, 4>;
    std::vector<Float4> m_positions, m_velocities;
    std::vector<std::array<float, 2>> m_material;
    std::vector<uint32_t> m_offsets, m_indices;
};
GpuPressure &gpuPressure();
