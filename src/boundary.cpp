#include "boundary.h"

#include <igl/blue_noise.h>

std::vector<Particle> sampleBoundary(const Mesh &mesh, const Scalar radius, const Scalar mass) {
    MatrixX3 barycentric;
    Eigen::VectorXi faceIndices;
    MatrixX3 positions;
    igl::blue_noise(mesh.vertices, mesh.faces, radius, barycentric, faceIndices, positions);

    std::vector<Particle> particles;
    for (const Vector3 pos : positions.rowwise()) {
        particles.push_back(Particle(pos, Vector3::Zero(), mass));
    }
    return particles;
}