#include "boundary.h"

#include "simulation.h"

#include <igl/blue_noise.h>

std::vector<Particle> sampleBoundary(
    const Mesh &mesh, const Scalar radius, const Scalar kernelRadius, const Scalar restDensity, NeighborSearch &search
) {
    MatrixX3 barycentric;
    Eigen::VectorXi faceIndices;
    MatrixX3 positions;
    igl::blue_noise(mesh.vertices, mesh.faces, radius, barycentric, faceIndices, positions);

    std::vector<Particle> particles;
    for (const Vector3 &pos : positions.rowwise()) {
        particles.push_back(Particle(pos, Vector3::Zero(), 0, true));
    }

    search.findNeighbors(particles, kernelRadius);
    for (Particle &particle : particles) {
        Scalar kernelSum = 0;
        for (const size_t j : particle.neighbors) {
            const Particle &neighbor = particles.at(j);
            kernelSum += cubicSplineKernel(particle.position - neighbor.position, kernelRadius);
        }

        // Wall-to-wall neighbors are only needed to initialize boundary masses.
        std::vector<size_t>().swap(particle.neighbors);
        constexpr Scalar gamma1 = 0.7f;
        particle.mass = restDensity * gamma1 / kernelSum;
    }

    return particles;
}