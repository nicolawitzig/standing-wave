#include "scene.h"

#include <igl/blue_noise.h>
#include <igl/readOBJ.h>

#include "simulation.h"

std::vector<Particle> Emitter::sample(const Scalar restDensity, const Scalar particleSpacing) const {
    const size_t numX = bounds.x() / particleSpacing;
    const size_t numY = bounds.y() / particleSpacing;
    const size_t numZ = bounds.z() / particleSpacing;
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
    igl::readOBJ(path.generic_string(), mesh.vertices, mesh.faces);
    return mesh;
}

std::vector<Particle> Collider::sample(
    const Scalar kernelRadius, const Scalar restDensity, NeighborSearch &search
) const {
    const Scalar samplingRadius = kernelRadius * samplingRadiusFactor;
    MatrixX3 barycentric;
    Eigen::VectorXi faceIndices;
    MatrixX3 positions;
    igl::blue_noise(mesh.vertices, mesh.faces, samplingRadius, barycentric, faceIndices, positions);

    std::vector<Particle> particles;
    for (const Vector3 &pos : positions.rowwise()) {
        particles.emplace_back(pos, Vector3::Zero(), 0, true);
    }

    search.findNeighbors(particles, kernelRadius);
    for (Particle &particle : particles) {
        Scalar kernelSum = 0;
        for (const size_t j : particle.neighbors) {
            const Particle &neighbor = particles.at(j);
            kernelSum += cubicSplineKernel(particle.position - neighbor.position, kernelRadius);
        }

        particle.mass = restDensity * massCoefficient / kernelSum;
    }

    return particles;
}