#include "marching_cubes.h"
 
#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <unordered_map>
 
#include "mc_tables.h"
 
namespace sw {
namespace {
 
// Point on the segment p0-p1 where the field is 0, given the values v0, v1 at the ends.
// v0 and v1 must have opposite sign (or one of them be 0).
// Watch out for v1 == v0 (division by zero).
Eigen::Vector3d interpolateCrossing(const Eigen::Vector3d &p0, const Eigen::Vector3d &p1, double v0, double v1) {
    assert((v0 != v1) && ((std::signbit(v0) != std::signbit(v1)) || (v0 == 0) || (v1 == 0)));
    Eigen::Vector3d p = p0 + ((-v0) / (v1 - v0)) * (p1 - p0);
    return p;
}
 
// Case index of one cell from its 8 corner values: bit c set if corner c is "inside".
// Use one fixed rule for values exactly equal to 0 and keep it everywhere.
int caseIndex(const std::array<double, 8> &cornerValues) {
    int index = 0;
    int currentPow = 1;
    for (double cv : cornerValues) {
        if (cv <= 0)
            index += currentPow;
        currentPow <<= 1;
    }
    return index;
}
 
} // namespace
 
// Run marching cubes on the whole grid and append the result to `mesh`.
void marchingCubes(const Grid& grid, Triangle_Mesh& mesh) {
    std::unordered_map<std::int64_t, int> meshVertices; //lookup so we dont add the same vertex multiple times
    for (int i = 0; i < grid.nx() - 1; ++i) {
        for (int j = 0; j < grid.ny() - 1; ++j) {
            for (int k = 0; k < grid.nz() - 1; ++k) {
                std::array<double, 8> cornerValues;
                std::array<Eigen::Vector3d, 8> cornerPos;
                for (int l = 0; l < 8; l++) {
                    cornerValues[l] =
                        grid.at(i + mc::kCornerOffset[l][0], j + mc::kCornerOffset[l][1], k + mc::kCornerOffset[l][2]);
                    cornerPos[l] = grid.position(
                        i + mc::kCornerOffset[l][0],
                        j + mc::kCornerOffset[l][1],
                        k + mc::kCornerOffset[l][2]
                    );
                }
                const int idx = caseIndex(cornerValues);
                if (mc::edgeTable[idx] == 0)
                    continue;
                const int *edges = mc::triTable[idx];
                for (int a = 0; edges[a] != -1; a += 3) { // should be safe by construction of lookup
                    std::array<int, 3> vertices;
                    for (int b = 0; b < 3; b++){
                        std::array<int, 2> e = mc::kEdgeCorners[edges[a+b]];
 
                        std::int64_t key = 0; // unique index s.t. vertices are only added once
                        const auto& o0 = mc::kCornerOffset[e[0]];
                        const auto& o1 = mc::kCornerOffset[e[1]];
                        for (int c = 0; c < 3; c++){     
                            if (o0[c] == o1[c]) continue; 
                            std::int64_t x = i + std::min(o0[0], o1[0]);
                            std::int64_t y = j + std::min(o0[1], o1[1]);
                            std::int64_t z = k + std::min(o0[2], o1[2]);
                            key = 3* (x * grid.ny() * grid.nz() + y * grid.nz() + z) + c;  // index of lower cube vertex + axis direction
                            break;
                        }
                        auto it = meshVertices.find(key);
                        if (it != meshVertices.end()) {
                            vertices[b] = it->second; 
                        }
                        else {
                            Eigen::Vector3d p = interpolateCrossing(cornerPos[e[0]], cornerPos[e[1]], cornerValues[e[0]], cornerValues[e[1]]);
                            vertices[b] = mesh.addVertex(p); 
                            meshVertices.emplace(key, vertices[b]);
                        }
                             
                    }
                    mesh.addTriangle(vertices[0], vertices[1], vertices[2]);
                }
            }
        }
    }
}
 
} // namespace sw