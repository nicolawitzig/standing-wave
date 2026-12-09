#pragma once

#include <filesystem>

#include "common.h"

struct Mesh {
    MatrixX3 vertices;
    MatrixX3i faces;

    void writeObj(const std::filesystem::path &path) const;

    [[nodiscard]] static Mesh readObj(const std::filesystem::path &path);
};
