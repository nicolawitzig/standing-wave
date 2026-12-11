#pragma once

#include <filesystem>
#include <span>

#include "simulation.h"
#include "scene_preset.h"

// Legacy binary VTK stores every numeric value in big-endian byte order.
template <typename T>
void writeBigEndian(std::ostream &out, T value) {
    const unsigned int one = 1;
    char *bytes = reinterpret_cast<char *>(&value);
    if (*reinterpret_cast<const char *>(&one) == 1)
        std::reverse(bytes, bytes + sizeof(value));
    out.write(bytes, sizeof(value));
}

void writeFrame(const std::filesystem::path &folder, size_t frame, double time, std::span<const Particle> particles);
void writeScene(const std::filesystem::path &folder, const Simulation &simulation, ScenePreset preset);
