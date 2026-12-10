#pragma once

#include <numbers>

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

struct Particle {
    Particle() = delete;

    [[nodiscard]] Particle(Vector3 position, Vector3 velocity, const Scalar mass, const bool isBoundary = false)
        : id(++s_nextParticleId), position(std::move(position)), velocity(std::move(velocity)), mass(mass),
          isBoundary(isBoundary) { }

    size_t id;
    Vector3 position;
    Vector3 velocity;
    Scalar mass;
    Scalar density = 0.0;
    Scalar pressure = 0.0;
    Scalar factor = 0.0; // k_i in Equation 79
    bool isBoundary;
    Vector3 acceleration = Vector3::Zero();
    std::vector<size_t> neighbors; // indices into particles, including this particle

  private:
    static size_t s_nextParticleId;
};

struct SolverInfo {
    int iterations = 0;
    Scalar error = 0.0; // mean positive residual divided by restDensity
};

/// Holds memory required for neighborhood search to avoid reallocating for every step
class NeighborSearch {
  public:
    void findNeighbors(std::vector<Particle> &particles, Scalar h);

  private:
    struct Cell {
        Eigen::Vector3i coordinates;
        std::vector<size_t> particles;
    };
    std::unordered_map<size_t, size_t> m_slotByKey;
    std::vector<Cell> m_cells;
};

struct SimulationParameters {
    [[nodiscard]] Scalar kernelRadius() const {
        return particleSpacing * 1.2 * 2;
    }

    Scalar restDensity = 1000;
    Scalar viscosity = 0.01;
    Scalar particleSpacing = 0.1;
    Vector3 gravity = Vector3(0, -9.81, 0);
    size_t maxIterations = 100;
    Scalar densityTolerance = 0.001;
    Scalar divergenceTolerance = 0.001;
};

struct Simulation {
    void init();
    void emitFluidParticles();
    Scalar step(Scalar dt);

    Scene scene;
    SimulationParameters parameters;
    NeighborSearch neighbor_search;

    std::vector<Particle> particles;
    std::vector<size_t> emissions;
    Scalar time = 0;
    SolverInfo divergenceInfo;
    SolverInfo densityInfo;
};
