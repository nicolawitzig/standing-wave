#include "mesh.h"

#include <igl/readOBJ.h>

Mesh Mesh::readObj(const std::filesystem::path &path) {
    Mesh mesh;
    igl::readOBJ(path.generic_string(), mesh.vertices, mesh.faces);
    return mesh;
}