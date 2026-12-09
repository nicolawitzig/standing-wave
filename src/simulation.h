#pragma once

#include <numbers>

#include "common.h"

struct Particle {
    [[nodiscard]] Particle(Vector3 position, Vector3 velocity, const Scalar mass, const bool isBoundary = false)
        : position(std::move(position)), velocity(std::move(velocity)), mass(mass), isBoundary(isBoundary) {
    }

    Vector3 position;
    Vector3 velocity;
    Scalar mass;
    Scalar density = 0.0;
    Scalar pressure = 0.0;
    Scalar factor = 0.0; // k_i in Equation 79
    bool isBoundary;
    Vector3 acceleration = Vector3::Zero();
    std::vector<size_t> neighbors; // indices into particles, including this particle
    unsigned int id = 0;
};

struct SolverInfo {
    int iterations = 0;
    Scalar error = 0.0; // mean positive residual divided by restDensity
};

// cubic-spline kernel, equation 4 in the paper
inline Scalar cubicSplineKernel(const Vector3 &r, const Scalar h) {
    const Scalar q = r.norm() / h;

    // normalization factor for 3 dimensions
    const Scalar sigma = 8.0 / (std::numbers::pi * h * h * h);

    if (q <= 0.5)
        return sigma * (1.0 + 6.0 * (q * q * q - q * q));
    if (q < 1.0)
        return sigma * 2.0 * std::pow(1.0 - q, 3);
    return 0.0;
}

/// Holds memory required for neighborhood search to avoid reallocating for every step
class NeighborSearch {
  public:
    void findNeighbors(std::vector<Particle> &particles, Scalar h, bool queryBoundary = true);

  private:
    struct Cell {
        Eigen::Vector3i coordinates;
        std::vector<size_t> particles;
    };
    std::unordered_map<size_t, size_t> m_slotByKey;
    std::vector<Cell> m_cells;
};
