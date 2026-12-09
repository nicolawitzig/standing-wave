#include "mesh.h"

#include <igl/readOBJ.h>
#include <igl/writeOBJ.h>
#include <stdexcept>

Mesh Mesh::readObj(const std::filesystem::path &path) {
    Mesh mesh;
    igl::readOBJ(path.generic_string(), mesh.vertices, mesh.faces);
    return mesh;
}

void Mesh::writeObj(const std::filesystem::path &path) const {
    if (!igl::writeOBJ(path.string(), vertices, faces))
        throw std::runtime_error("Could not write channel mesh to " + path.string());
}
