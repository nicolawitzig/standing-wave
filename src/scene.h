#pragma once

#include <filesystem>
#include <vector>

#include "common.h"

class NeighborSearch;
struct Particle;

/// Emits fluid particles over time at the specified rate.
/// The bounds of the emitter are sampled uniformly at each emission according to the density.
struct Emitter {
    [[nodiscard]] std::vector<Particle> sample(Scalar restDensity, Scalar particleSpacing) const;

    Vector3 bounds;
    Transform3 transform;
    Scalar emissionInterval;
    Vector3 emissionVelocity;
};

struct Mesh {
    [[nodiscard]] static Mesh readObj(const std::filesystem::path &path);

    MatrixX3 vertices;
    MatrixX3i faces;
};

/// A static boundary for the fluid simulation.
/// Colliders are defined by a mesh which is sampled using blue noise to determine the boundary particles.
struct Collider {
    [[nodiscard]] std::vector<Particle> sample(Scalar kernelRadius, Scalar restDensity, NeighborSearch &search) const;

    Mesh mesh;
    Transform3 transform;
    /// the poisson disk radius for blue noise sampling relative to the kernel radius
    Scalar samplingRadiusFactor = 0.5;
    /// the gamma_1 correction coefficient for the boundary particle mass
    Scalar massCoefficient;
};

struct Scene {
    std::vector<Emitter> emitters;
    std::vector<Collider> colliders;
};