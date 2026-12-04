#pragma once

#include <Eigen/Core>
#include <vector>

using Vec3 = Eigen::Vector3d;

struct Particle {
    Vec3 position;
    Vec3 velocity;
    double mass;
    unsigned int id;
    double density = 0.0;
    double pressure = 0.0;              // scratch for the CPU pressure passes
    double factor = 0.0;                // k_i in Equation 79
    Vec3 acceleration = Vec3::Zero();
    std::vector<size_t> neighbors;      // indices into particles, including this particle
};

struct SolverInfo {
    int iterations = 0;
    double error = 0.0; // mean positive residual divided by restDensity
};
