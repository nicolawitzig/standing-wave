#include "wintiwelle.h"
#include <algorithm>
#include <cmath>

namespace wintiwelle {
namespace {
#include "../models/wintiwelle/channel_mesh.inc"
constexpr Scalar width = 5.0f, poolDepth = 0.26f, poolLength = 2.4f, inletDepth = 0.30f;
}

Mesh channelMesh() {
    Mesh mesh;
    mesh.vertices.resize(std::size(vertices), 3);
    mesh.faces.resize(std::size(faces), 3);
    for (size_t i = 0; i < std::size(vertices); ++i)
        mesh.vertices.row(i) = Eigen::Map<const Eigen::RowVector3d>(vertices[i]).cast<Scalar>();
    for (size_t i = 0; i < std::size(faces); ++i)
        mesh.faces.row(i) = Eigen::Map<const Eigen::RowVector3i>(faces[i]);
    return mesh;
}

Scalar seedPool(std::vector<Particle>& fluid, size_t count, Scalar restDensity) {
    const Scalar spacing = std::min(poolDepth, std::cbrt(poolLength * width * poolDepth / count));
    const size_t columns = std::max<size_t>(1, std::floor(width / spacing));
    const size_t slices = std::max<size_t>(1, std::floor(poolLength / spacing));
    // Boundary samples sit on the bed. Start one spacing above them and use
    // the same pitch as the particle mass assumes, including in partial layers.
    const Vector3 origin(66.5f + (poolLength - (slices - 1) * spacing) / 2, spacing,
                         4.0f + (width - (columns - 1) * spacing) / 2);
    const Scalar mass = restDensity * spacing * spacing * spacing;
    for (size_t i = 0; i < count; ++i) {
        const Vector3 cell((i / columns) % slices, i / (slices * columns), i % columns);
        fluid.emplace_back(origin + spacing * cell, Vector3::Zero(), mass);
    }
    return spacing;
}

void emitLayer(std::vector<Particle>& particles, size_t fluidCount, Scalar spacing, Scalar restDensity) {
    const int rows = std::max(1, int(std::round(inletDepth / spacing)));
    const int columns = std::max(1, int(std::floor(width / spacing)));
    const Vector3 origin(inletX + spacing / 2, 2.5f + spacing, 9.35f + (width - (columns - 1) * spacing) / 2);
    const Scalar mass = restDensity * spacing * spacing * spacing;
    std::vector<Particle> layer;
    auto boundary = particles.begin() + fluidCount;
    for (int y = 0; y < rows; ++y) {
        for (int z = 0; z < columns; ++z) {
            const Vector3 pos = origin + spacing * Vector3(0, y, z);
            const bool occupied = std::any_of(particles.begin(), boundary, [&](const Particle& p) {
                return (p.position - pos).squaredNorm() < 0.64f * spacing * spacing;
            });
            if (!occupied) layer.emplace_back(pos, Vector3(inletSpeed, 0, 0), mass);
        }
    }
    particles.insert(boundary, layer.begin(), layer.end());
}

bool outside(const Particle& particle) {
    const Vector3& p = particle.position;
    const bool pastOutlet = p.x() >= 63.543209f &&
        (2.098997f - p.z()) * 8.292142f >= (p.x() - 63.543209f) * 1.868176f;
    return pastOutlet || p.y() < -0.5f;
}
}
