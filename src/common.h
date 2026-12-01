#pragma once

#include <Eigen/Core>

using Scalar = float;
using Vector3 = Eigen::Vector3<Scalar>;
using MatrixX3 = Eigen::MatrixX3<Scalar>;
using MatrixX3i = Eigen::MatrixX3i;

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
};