// mesh.h
// Triangle mesh produced by marching cubes.
//
// Vertices are stored as positions, triangles as triples of indices into `vertices`.
// Start with unshared vertices (every triangle adds its own 3 vertices). Since all
// vertex creation goes through addVertex(), sharing vertices later only means
// changing the code that calls it, not this struct.
#pragma once

#include <array>
#include <vector>

#include <Eigen/Core>

namespace sw {

struct Mesh {
    std::vector<Eigen::Vector3d> vertices;
    std::vector<std::array<int, 3>> triangles;
    std::vector<Eigen::Vector3d> normals; // empty until computed; same size as vertices when filled

    int addVertex(const Eigen::Vector3d &p) {
        vertices.push_back(p);
        return vertices.size() - 1;
    }

    // The order of a, b, c decides which side the normal points to.
    void addTriangle(int a, int b, int c) {
        triangles.push_back({a, b, c});
    }

    int numVertices() const {
        return vertices.size();
    }
    int numTriangles() const {
        return triangles.size();
    }
    bool empty() const {
        return triangles.empty();
    }

    void clear() {
        vertices.clear();
        triangles.clear();
        normals.clear();
    }

    // Optional, add later: area, per-vertex normals from face normals, validity check
    // (every index < vertices.size()).
};

} // namespace sw