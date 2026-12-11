#pragma once

#include <filesystem>
#include <vector>

#include "common.h"

class NeighborSearch;
struct Particle;

/// Emits fluid particles over time at the specified rate.
/// The bounds of the emitter are sampled uniformly at each emission according to the density.
struct Emitter {
    static constexpr Scalar once = std::numeric_limits<Scalar>::max();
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

// The normal points into the half-space where fluid is removed.
struct KillPlane {
    Vector3 point;
    Vector3 normal;
};

struct KillBox {
    Eigen::Isometry3f worldToBox;
    Vector3 halfExtents;
};

struct Scene {
    [[nodiscard]] bool removes(const Vector3 &position) const;
    std::vector<KillPlane> killPlanes;
    std::vector<KillBox> killBoxes;
    std::vector<Emitter> emitters;
    std::vector<Collider> colliders;
};
