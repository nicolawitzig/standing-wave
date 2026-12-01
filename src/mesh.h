#pragma once

#include <filesystem>

#include "common.h"

struct Mesh {
    MatrixX3 vertices;
    MatrixX3i faces;

    [[nodiscard]] static Mesh readObj(const std::filesystem::path &path);
};
