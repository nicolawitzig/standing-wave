#pragma once

#include <bit>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <glm/glm.hpp>

namespace sw { struct Triangle_Mesh; }

// Local playback cache. The file is a header, batches, vertices and zero-based
// triangle indices. A batch adds 'base' to every index in its range.
namespace playback {
using glm::vec3;
using u32 = std::uint32_t;
using u16 = std::uint16_t;
struct Batch {
    u32 count, base;
};
struct Vertex {
    u16 x, y, z;
    std::int8_t nx, ny; // octahedral unit vector
};
struct WideVertex {
    vec3 position;
    std::int8_t nx, ny;
    u16 padding;
};

struct Header {
    u32 magic = 0x314d5753; // SWM1
    u32 vertices, indices, batches;
    vec3 lo, extent;
    u32 wide; // 0 = compact, 1 = float32 xyz + packed normal and uint32 indices

    size_t vertexBytes() const { return size_t(vertices) * (wide ? sizeof(WideVertex) : sizeof(Vertex)); }
    size_t bytes() const { return vertexBytes() + size_t(indices) * (wide ? 4 : 2); }
    size_t offset() const { return sizeof(*this) + sizeof(Batch) * batches; }
    bool valid(size_t fileSize) const {
        return magic == Header{}.magic && wide <= 1 && vertices && indices && indices % 3 == 0 &&
               batches && batches <= indices / 3 && indices <= INT32_MAX && vertices <= INT32_MAX &&
               offset() + bytes() == fileSize;
    }
};
static_assert(std::endian::native == std::endian::little);
static_assert(sizeof(Header) == 44 && sizeof(Batch) == 8 && sizeof(Vertex) == 8);
static_assert(sizeof(WideVertex) == 16);

void writeMesh(const sw::Triangle_Mesh &mesh, const std::filesystem::path &path);
void writeScene(const std::filesystem::path &input, const std::filesystem::path &output);
} // namespace playback
