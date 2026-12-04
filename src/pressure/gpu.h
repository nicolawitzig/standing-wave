#pragma once

#include "particles.h"
#include "device.h"
#include <array>
#include <cstdint>

class GpuPressure {
public:
    GpuPressure();
    void invalidateGeometry() { geometryValid = false; }
    bool solve(std::vector<Particle>& particles, double h, double dt, double restDensity,
               bool densitySolve, double tolerance, int limit, SolverInfo& info);
private:
    void prepare(const std::vector<Particle>& particles, double restDensity);
    std::unique_ptr<ComputeDevice> device;
    bool required = false;
    bool geometryValid = false;
    using Float4 = std::array<float, 4>;
    std::vector<Float4> positions, velocities;
    std::vector<std::array<float, 2>> material;
    std::vector<uint32_t> offsets, indices;
};
GpuPressure& gpuPressure();
