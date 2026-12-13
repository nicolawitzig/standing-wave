#include "scene.h"

#include <igl/blue_noise.h>
#include <igl/readOBJ.h>

#include "simulation.h"

std::vector<Particle> Emitter::sample(const Scalar restDensity, const Scalar particleSpacing) const {
    // Allow one float ULP so a fitted grid of N cells does not round down to N - 1.
    const auto cells = [particleSpacing](Scalar length) {
        return static_cast<size_t>(std::nextafter(length / particleSpacing, std::numeric_limits<Scalar>::infinity()));
    };
    const size_t numX = cells(bounds.x());
    const size_t numY = cells(bounds.y());
    const size_t numZ = cells(bounds.z());
    const Vector3 offset = Vector3(particleSpacing, particleSpacing, particleSpacing) / 2;

    std::vector<Particle> particles;
    particles.reserve(numX * numY * numZ);
    for (int x = 0; x < numX; ++x) {
        for (int y = 0; y < numY; ++y) {
            for (int z = 0; z < numZ; ++z) {
                const Vector3 position = transform * (Vector3(x, y, z) * particleSpacing + offset);
                const Scalar mass = restDensity * particleSpacing * particleSpacing * particleSpacing;
                particles.emplace_back(position, emissionVelocity, mass);
            }
        }
    }
    return particles;
}

Mesh Mesh::readObj(const std::filesystem::path &path) {
    Mesh mesh;
    if (!igl::readOBJ(path.generic_string(), mesh.vertices, mesh.faces))
        throw std::runtime_error("Could not read collider mesh " + path.string());
    return mesh;
}

std::vector<Particle> Collider::sample(const Scalar kernelRadius, const Scalar restDensity) const {
    const Scalar samplingRadius = kernelRadius * samplingRadiusFactor;
    MatrixX3 barycentric;
    Eigen::VectorXi faceIndices;
    MatrixX3 positions;
    igl::blue_noise(mesh.vertices, mesh.faces, samplingRadius, barycentric, faceIndices, positions);

    std::vector<Particle> particles;
    particles.reserve(positions.rows());
    for (const Vector3 &pos : positions.rowwise()) {
        particles.emplace_back(pos, Vector3::Zero(), 0);
    }

    // Compute weights within this collider before adding it to the static grid.
    NeighborSearch().findNeighbors(particles, kernelRadius, {});
    for (Particle &particle : particles) {
        Scalar kernelSum = 0;
        for (const size_t j : particle.neighbors) {
            const Particle &neighbor = particles.at(j);
            kernelSum += cubicSplineKernel(particle.position - neighbor.position, kernelRadius);
        }

        std::vector<size_t>().swap(particle.neighbors);
        particle.mass = restDensity * massCoefficient / kernelSum;
    }

    return particles;
}

bool Scene::removes(const Vector3 &position) const {
    for (const auto &plane : killPlanes)
        if (plane.normal.dot(position - plane.point) >= 0) return true;
    for (const auto &box : killBoxes)
        if (((box.worldToBox * position).cwiseAbs().array() <= box.halfExtents.array()).all()) return true;
    return false;
}
