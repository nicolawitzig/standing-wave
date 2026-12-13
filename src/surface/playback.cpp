#include "playback.h"
#include "triangle_mesh.h"

#include <algorithm>
#include <fstream>
#include <igl/readOBJ.h>

namespace playback {
namespace fs = std::filesystem;
namespace {

// Project a unit direction onto an octahedron and fold its lower half onto the
// upper half. Two signed bytes then suffice. The vertex shader unfolds it.
glm::i8vec2 encodeNormal(vec3 n) {
    const float length = glm::dot(glm::abs(n), vec3(1)); // |x| + |y| + |z|
    if (length == 0) return {0, 0};
    glm::vec2 xy = glm::vec2(n) / length;
    if (n.z < 0)
        xy = (1.f - glm::abs(glm::vec2(xy.y, xy.x))) * glm::vec2(xy.x < 0 ? -1 : 1, xy.y < 0 ? -1 : 1);
    return glm::i8vec2(glm::round(127.f * xy));
}

// Keep triangle order. Each draw uses the smallest vertex ID in the run as
// its base, so a mesh with millions of vertices can still use 16-bit indices.
std::vector<Batch> makeBatches(const sw::Triangle_Mesh &mesh) {
    std::vector<Batch> batches;
    u32 low = UINT32_MAX, high = 0, count = 0;
    for (const auto &triangle : mesh.triangles) {
        auto [a, b] = std::minmax_element(triangle.begin(), triangle.end());
        const u32 first = *a, last = *b;
        if (last - first > UINT16_MAX) return {}; // a single triangle needs wide indices
        if (std::max(high, last) - std::min(low, first) > UINT16_MAX) {
            batches.push_back({count, low});
            low = first;
            high = last;
            count = 0;
        }
        low = std::min(low, first);
        high = std::max(high, last);
        count += 3;
    }
    batches.push_back({count, low});
    return batches;
}

template<class T>
void writeArray(std::ofstream &out, const std::vector<T> &v) {
    out.write(reinterpret_cast<const char *>(v.data()), sizeof(T) * v.size());
}

} // namespace

void writeMesh(const sw::Triangle_Mesh &mesh, const fs::path &path) {
    if (mesh.empty() || mesh.vertices.size() > INT32_MAX || mesh.triangles.size() > INT32_MAX / 3)
        throw std::runtime_error("Invalid playback mesh size");

    const auto nv = static_cast<u32>(mesh.vertices.size());
    const auto ni = static_cast<u32>(3 * mesh.triangles.size());
    std::vector<vec3> positions, normals(nv, vec3(0));
    positions.reserve(nv);
    vec3 lo(INFINITY), hi(-INFINITY);
    for (const auto &v : mesh.vertices) {
        const auto &p = positions.emplace_back(v.x(), v.y(), v.z());
        lo = glm::min(lo, p);
        hi = glm::max(hi, p);
    }

    // Accumulate area-weighted normals once, before rounding the positions.
    for (auto [a, b, c] : mesh.triangles) {
        if (u32(a) >= nv || u32(b) >= nv || u32(c) >= nv)
            throw std::runtime_error("Invalid playback triangle");
        const vec3 n = glm::cross(positions[b] - positions[a], positions[c] - positions[a]);
        normals[a] += n;
        normals[b] += n;
        normals[c] += n;
    }

    auto batches = makeBatches(mesh);
    const bool wide = batches.empty();
    if (wide) batches.push_back({ni, 0});
    const Header header{.vertices = nv, .indices = ni, .batches = u32(batches.size()),
                        .lo = lo, .extent = hi - lo, .wide = wide};
    std::ofstream out;
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.open(path, std::ios::binary);
    out.write(reinterpret_cast<const char *>(&header), sizeof(header));
    writeArray(out, batches);
    if (wide) {
        std::vector<WideVertex> vertices(nv);
        for (u32 i = 0; i < nv; ++i) {
            const auto n = encodeNormal(normals[i]);
            vertices[i] = {positions[i], n.x, n.y, 0};
        }
        writeArray(out, vertices);
        static_assert(sizeof(std::array<int, 3>) == 3 * sizeof(u32));
        writeArray(out, mesh.triangles);
    } else {
        const vec3 scale = 65535.f / glm::max(header.extent, vec3(1.e-20f));
        std::vector<Vertex> vertices(nv);
        for (u32 i = 0; i < nv; ++i) {
            const auto q = glm::u16vec3(glm::clamp((positions[i] - lo) * scale + .5f, 0.f, 65535.f));
            const auto n = encodeNormal(normals[i]);
            vertices[i] = {q.x, q.y, q.z, n.x, n.y};
        }
        writeArray(out, vertices);
        std::vector<u16> indices;
        indices.reserve(ni);
        size_t face = 0;
        for (auto [count, base] : batches) {
            const size_t end = face + count / 3;
            for (; face < end; ++face)
                for (int id : mesh.triangles[face])
                    indices.push_back(static_cast<u16>(id - base));
        }
        writeArray(out, indices);
    }
    out.close();
}

// The simulator exports one stationary collider alongside the VTK frames.
void writeScene(const fs::path &input, const fs::path &output) {
    for (const auto name : {"wave_channel.obj", "scene.obj"}) {
        const auto path = input / name;
        if (!fs::exists(path)) continue;
        Eigen::MatrixXd vertices;
        Eigen::MatrixXi faces;
        if (!igl::readOBJ(path.string(), vertices, faces) || vertices.cols() != 3 || faces.cols() != 3)
            throw std::runtime_error("Invalid scene mesh: " + path.string());
        sw::Triangle_Mesh scene;
        for (const auto &v : vertices.rowwise()) scene.addVertex(v.transpose());
        for (const auto &f : faces.rowwise()) scene.addTriangle(f[0], f[1], f[2]);
        writeMesh(scene, (output / name).replace_extension(".swm"));
        break;
    }
}
} // namespace playback
