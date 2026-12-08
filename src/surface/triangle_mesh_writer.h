// mesh_writer.h
// Write a triangle Mesh to a Wavefront OBJ file (viewable in ParaView, MeshLab, Blender).
#pragma once

#include <fstream>
#include <iomanip>
#include <string>

#include "triangle_mesh.h"

namespace sw {

// Returns true on success. OBJ indices are 1-based, hence the +1.
// Triangles are written as stored, so the winding (outward normals) is preserved.
inline bool writeOBJ(const Triangle_Mesh &mesh, const std::string &path) {
    std::ofstream out(path);
    if (!out)
        return false;

    out << std::setprecision(9);
    out << "# vertices: " << mesh.vertices.size() << "  triangles: " << mesh.triangles.size() << "\n";

    for (const auto &v : mesh.vertices)
        out << "v " << v.x() << " " << v.y() << " " << v.z() << "\n";

    for (const auto &t : mesh.triangles)
        out << "f " << t[0] + 1 << " " << t[1] + 1 << " " << t[2] + 1 << "\n";

    return static_cast<bool>(out);
}

} // namespace sw