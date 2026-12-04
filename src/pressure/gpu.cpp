#include "gpu.h"
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <algorithm>
#include <stdexcept>

#ifndef SPH_GPU
std::unique_ptr<ComputeDevice> openPressureDevice() {
    throw std::runtime_error("built without a GPU backend");
}
#endif

GpuPressure& gpuPressure() {
    static GpuPressure solver;
    return solver;
}

GpuPressure::GpuPressure() {
    const char* env = std::getenv("SPH_PRESSURE_BACKEND");
    const std::string mode = env ? env : "auto";
    required = mode == "gpu";
    if (mode != "cpu" && mode != "auto" && !required)
        throw std::runtime_error("SPH_PRESSURE_BACKEND must be auto, cpu or gpu");
    if (mode != "cpu") {
        try {
            device = openPressureDevice();
        } catch (const std::exception& e) {
            if (required) throw;
            std::cerr << "GPU pressure unavailable: " << e.what() << '\n';
        }
    }
    std::cerr << "Pressure backend: " << (device ? device->name : "CPU (OpenMP)") << '\n';
}

void GpuPressure::prepare(const std::vector<Particle>& particles, double restDensity) {
    const size_t n = particles.size();
    if (n >= UINT32_MAX) throw std::runtime_error("GPU particle index overflow");
    positions.resize(n);
    material.resize(n);
    offsets.resize(n+1);
    size_t edges = 0;
    for (size_t i = 0; i < n; ++i) {
        const Particle& p = particles[i];
        positions[i] = {float(p.position.x()), float(p.position.y()), float(p.position.z()), float(p.mass)};
        material[i] = {float(p.density - restDensity), float(p.factor / (p.density * p.density))};
        offsets[i] = static_cast<uint32_t>(edges);
        if (p.neighbors.size() > UINT32_MAX - edges) throw std::runtime_error("GPU neighbour index overflow");
        edges += p.neighbors.size();
    }
    offsets[n] = static_cast<uint32_t>(edges);
    indices.resize(edges);
    for (size_t i = 0; i < n; ++i)
        std::copy(particles[i].neighbors.begin(), particles[i].neighbors.end(), indices.begin() + offsets[i]);

    auto upload = [&](Buffer slot, const auto& data) {
        const size_t bytes = data.size() * sizeof(data[0]);
        device->reserve(slot, bytes);
        device->write(slot, data.data(), bytes);
    };
    upload(Positions, positions);
    upload(Material, material);
    upload(Offsets, offsets);
    upload(Indices, indices);
    device->reserve(Gradients, edges * sizeof(Float4));
}

bool GpuPressure::solve(std::vector<Particle>& particles, double h, double dt, double restDensity,
                        bool densitySolve, double tolerance, int limit, SolverInfo& info) {
    if (!device) return false;
    try {
        const size_t n = particles.size();
        const size_t groups = (n + groupSize - 1) / groupSize;
        if (!geometryValid) prepare(particles, restDensity);
        velocities.resize(n);
        for (size_t i = 0; i < n; ++i) {
            const Vec3& v = particles[i].velocity;
            velocities[i] = {float(v.x()), float(v.y()), float(v.z()), 0};
        }

        // Match Params and Progress in kernels.inc (only 32-bit scalar fields).
        struct { uint32_t count, density, minimum, maximum; float h, derivativeScale, dt, tolerance; } params{
            uint32_t(n), uint32_t(densitySolve), densitySolve ? 2u : 1u, uint32_t(limit),
            float(h), float(8.0 / (3.141592653589793 * std::pow(h,4))), float(dt), float(tolerance * restDensity)};
        struct { uint32_t iterations, done; float meanError; } progress{};
        static_assert(sizeof(params) == 32 && sizeof(progress) == 12);
        device->reserve(Parameters, sizeof(params));
        device->reserve(Status, sizeof(progress));
        device->reserve(Velocities, n * sizeof(Float4));
        device->reserve(Coefficients, n * sizeof(float));
        device->reserve(GroupErrors, groups * sizeof(float));
        device->write(Parameters, &params, sizeof(params));
        device->write(Status, &progress, sizeof(progress));
        device->write(Velocities, velocities.data(), n * sizeof(Float4));
        if (!geometryValid) device->dispatch(BuildGradients, groups);
        geometryValid = true;

        // Each iteration checks convergence on-device. Batch dispatches to amortize CPU waits.
        while (!progress.done) {
            const int batch = densitySolve ? 3 : 8;
            for (int k = 0; k < batch; ++k) {
                device->dispatch(Estimate, groups);
                device->dispatch(CheckError, 1);
                device->dispatch(Correct, groups);
            }
            device->read(Status, &progress, sizeof(progress));
        }
        if (!std::isfinite(progress.meanError)) throw std::runtime_error("nonfinite GPU pressure residual");
        device->read(Velocities, velocities.data(), n * sizeof(Float4));
        for (const auto& v : velocities)
            if (!std::isfinite(v[0]) || !std::isfinite(v[1]) || !std::isfinite(v[2]))
                throw std::runtime_error("nonfinite GPU velocity");

        // Commit only after a complete solve, so fallback can retry the same CPU state.
        for (size_t i = 0; i < n; ++i)
            particles[i].velocity = Vec3(velocities[i][0], velocities[i][1], velocities[i][2]);
        info = {int(progress.iterations), progress.meanError / restDensity};
        return true;
    } catch (const std::exception& e) {
        if (required) throw;
        std::cerr << "GPU pressure failed: " << e.what() << ". Continuing on CPU.\n";
        device.reset();
        return false;
    }
}
