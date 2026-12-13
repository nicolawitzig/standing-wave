#include "gpu.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

#ifndef SPH_GPU
std::unique_ptr<ComputeDevice> openPressureDevice() {
    throw std::runtime_error("built without a GPU backend");
}
#endif

GpuPressure &gpuPressure() {
    static GpuPressure s_solver;
    return s_solver;
}

GpuPressure::GpuPressure() {
    const char *env = std::getenv("SPH_PRESSURE_BACKEND");
    const std::string mode = env ? env : "auto";
    m_required = mode == "gpu";
    if (mode != "cpu" && mode != "auto" && !m_required)
        throw std::runtime_error("SPH_PRESSURE_BACKEND must be auto, cpu or gpu");
    if (mode != "cpu") {
        try {
            m_device = openPressureDevice();
        } catch (const std::exception &e) {
            if (m_required)
                throw;
            std::cerr << "GPU pressure unavailable: " << e.what() << '\n';
        }
    }
    std::cerr << "Pressure backend: " << (m_device ? m_device->name : "CPU (OpenMP)") << '\n';
}

void GpuPressure::prepare(const Simulation &sim) {
    const auto &particles = sim.particles;
    const Scalar restDensity = sim.parameters.restDensity;
    const size_t n = particles.size();
    if (n + sim.boundary.size() >= UINT32_MAX)
        throw std::runtime_error("GPU particle index overflow");
    m_positions.resize(n);
    m_material.resize(n);
    m_offsets.resize(n + 1);
    size_t edges = 0;
    for (size_t i = 0; i < n; ++i) {
        const Particle &p = particles[i];
        m_positions[i] = {float(p.position.x()), float(p.position.y()), float(p.position.z()), float(p.mass)};
        m_material[i] = {float(p.density - restDensity), float(p.factor / (p.density * p.density))};
        m_offsets[i] = static_cast<uint32_t>(edges);
        if (p.neighbors.size() > UINT32_MAX - edges)
            throw std::runtime_error("GPU neighbour index overflow");
        edges += p.neighbors.size();
    }
    m_offsets[n] = static_cast<uint32_t>(edges);
    m_indices.resize(edges);
    for (size_t i = 0; i < n; ++i)
        std::copy(particles[i].neighbors.begin(), particles[i].neighbors.end(), m_indices.begin() + m_offsets[i]);

    auto upload = [&](Buffer slot, const auto &data) {
        const size_t bytes = data.size() * sizeof(data[0]);
        m_device->reserve(slot, bytes);
        if (bytes) m_device->write(slot, data.data(), bytes);
    };
    if (m_boundaryOwner != &sim) {
        // Position and mass have the same layout as a float4 in both kernels.
        static_assert(sizeof(BoundaryParticle) == sizeof(Float4));
        upload(Boundary, sim.boundary);
        m_boundaryOwner = &sim;
    }
    upload(Positions, m_positions);
    upload(Material, m_material);
    upload(Offsets, m_offsets);
    upload(Indices, m_indices);
    m_device->reserve(Gradients, edges * sizeof(Float4));
}

bool GpuPressure::solve(Simulation &sim, Scalar dt, bool densitySolve, SolverInfo &info) {
    if (!m_device)
        return false;
    try {
        auto &particles = sim.particles;
        const size_t n = particles.size();
        const auto &settings = sim.parameters;
        const Scalar h = settings.kernelRadius();
        const Scalar tolerance = densitySolve ? settings.densityTolerance : settings.divergenceTolerance;
        const size_t groups = (n + groupSize - 1) / groupSize;
        if (m_boundaryOwner != &sim) invalidateGeometry();
        if (!m_geometryValid) prepare(sim);
        m_velocities.resize(n);
        for (size_t i = 0; i < n; ++i) {
            const Vector3 &v = particles[i].velocity;
            m_velocities[i] = {float(v.x()), float(v.y()), float(v.z()), 0};
        }

        // Match Params and Progress in kernels.inc (only 32-bit scalar fields).
        struct {
            uint32_t count, density, minimum, maximum;
            float h, derivativeScale, dt, tolerance;
        } params{
            uint32_t(n),
            uint32_t(densitySolve),
            densitySolve ? 2u : 1u,
            uint32_t(settings.maxIterations),
            float(h),
            float(8.0 / (3.141592653589793 * std::pow(h, 4))),
            float(dt),
            float(tolerance * settings.restDensity)
        };
        struct {
            uint32_t iterations, done;
            float meanError;
        } progress{};
        static_assert(sizeof(params) == 32 && sizeof(progress) == 12);
        m_device->reserve(Parameters, sizeof(params));
        m_device->reserve(Status, sizeof(progress));
        m_device->reserve(Velocities, n * sizeof(Float4));
        m_device->reserve(Coefficients, n * sizeof(float));
        m_device->reserve(GroupErrors, groups * sizeof(float));
        m_device->write(Parameters, &params, sizeof(params));
        m_device->write(Status, &progress, sizeof(progress));
        m_device->write(Velocities, m_velocities.data(), n * sizeof(Float4));
        if (!m_geometryValid)
            m_device->dispatch(BuildGradients, groups);
        m_geometryValid = true;

        // Each iteration checks convergence on-device. Batch dispatches to amortize CPU waits.
        while (!progress.done) {
            const int batch = densitySolve ? 3 : 8;
            for (int k = 0; k < batch; ++k) {
                m_device->dispatch(Estimate, groups);
                m_device->dispatch(CheckError, 1);
                m_device->dispatch(Correct, groups);
            }
            m_device->read(Status, &progress, sizeof(progress));
        }
        if (!std::isfinite(progress.meanError))
            throw std::runtime_error("nonfinite GPU pressure residual");
        m_device->read(Velocities, m_velocities.data(), n * sizeof(Float4));
        for (const auto &v : m_velocities)
            if (!std::isfinite(v[0]) || !std::isfinite(v[1]) || !std::isfinite(v[2]))
                throw std::runtime_error("nonfinite GPU velocity");

        // Commit only after a complete solve, so fallback can retry the same CPU state.
        for (size_t i = 0; i < n; ++i)
            particles[i].velocity = Vector3(m_velocities[i][0], m_velocities[i][1], m_velocities[i][2]);
        info = {int(progress.iterations), progress.meanError / settings.restDensity};
        return true;
    } catch (const std::exception &e) {
        if (m_required)
            throw;
        std::cerr << "GPU pressure failed: " << e.what() << ". Continuing on CPU.\n";
        m_device.reset();
        return false;
    }
}
