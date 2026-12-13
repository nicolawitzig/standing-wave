#pragma once

#include <numbers>
#include <span>
#include <optional>

#include "common.h"
#include "scene.h"

// cubic-spline kernel, equation 4 in the paper
inline Scalar cubicSplineKernel(const Vector3 &r, const Scalar h) {
    const Scalar q = r.norm() / h;

    // normalization factor for 3 dimensions
    const Scalar sigma = 8.0 / (std::numbers::pi_v<Scalar> * h * h * h);

    if (q <= 0.5)
        return sigma * (1.0 + 6.0 * (q * q * q - q * q));
    if (q < 1.0)
        return sigma * 2.0 * std::pow(1.0 - q, 3);
    return 0.0;
}

struct BoundaryParticle {
    Vector3 position;
    Scalar mass;
};

struct Particle {
    Particle() = delete;

    [[nodiscard]] Particle(Vector3 position, Vector3 velocity, const Scalar mass)
        : id(++s_nextParticleId), position(std::move(position)), velocity(std::move(velocity)), mass(mass) { }

    unsigned int id;
    Vector3 position;
    Vector3 velocity;
    Scalar mass;
    Scalar density = 0.0;
    Scalar pressure = 0.0;
    Scalar factor = 0.0; // k_i in Equation 79
    Vector3 acceleration = Vector3::Zero();
    // Indices address fluid first (including self), then the static boundary.
    std::vector<size_t> neighbors;

  private:
    static unsigned int s_nextParticleId;
};

struct SolverInfo {
    int iterations = 0;
    Scalar error = 0.0; // mean positive residual divided by restDensity
};

/// Retains occupied grid cells between fixed-radius neighbor searches.
class NeighborSearch {
  public:
    void setBoundary(std::span<const BoundaryParticle> boundary, Scalar h);
    void findNeighbors(std::vector<Particle> &particles, Scalar h, std::span<const BoundaryParticle> boundary);

  private:
    struct Cell {
        Eigen::Vector3i coordinates;
        std::vector<size_t> indices;
    };
    struct CellHash {
        size_t operator()(const Vector3i &c) const {
            return (size_t(c.x()) * 73856093u) ^ (size_t(c.y()) * 19349663u) ^ (size_t(c.z()) * 83492791u);
        }
    };
    void removeFromCell(size_t index);

    std::unordered_map<Vector3i, std::vector<size_t>, CellHash> m_boundaryCells;
    std::unordered_map<Vector3i, size_t, CellHash> m_slotByKey;
    std::vector<Vector3i> m_particleCells;
    std::vector<Cell> m_cells;
};

struct SimulationParameters {
    [[nodiscard]] Scalar kernelRadius() const {
        return particleSpacing * kernelRadiusFactor;
    }

    Scalar kernelRadiusFactor = 2;
    Scalar restDensity = 1000;
    Scalar viscosity = 0.01;
    Scalar particleSpacing = 0.1;
    Vector3 gravity = Vector3(0, -9.81, 0);
    size_t maxIterations = 100;
    Scalar densityTolerance = 0.001;
    Scalar divergenceTolerance = 0.001;
};

struct Simulation {
    void init(std::optional<size_t> initialCount = std::nullopt);
    void emitFluidParticles();
    Scalar step(Scalar maxDt);
    void advanceTo(double targetTime, Scalar maxDt);
    std::span<const Particle> fluid() const {
        return particles;
    }

    Scene scene;
    SimulationParameters parameters;
    NeighborSearch neighbor_search;

    std::vector<Particle> particles; // Fluid only
    std::vector<BoundaryParticle> boundary;
    std::vector<size_t> emissions;
    double time = 0;
    SolverInfo divergenceInfo;
    SolverInfo densityInfo;
};
