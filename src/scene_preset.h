#pragma once

#include "scene.h"

#include <map>
#include <optional>

enum class ScenePreset {
    Cube, Waterfall, Wintiwelle
};

const std::map<std::string, ScenePreset> ScenePresets {
    { "cube", ScenePreset::Cube }, { "waterfall", ScenePreset::Waterfall }, { "wintiwelle", ScenePreset::Wintiwelle }
};

[[nodiscard]] size_t defaultParticleCount(ScenePreset preset);
[[nodiscard]] Scalar presetSpacing(ScenePreset preset, size_t count);
[[nodiscard]] Scene setupScene(ScenePreset preset, Scalar spacing, std::optional<size_t> count = std::nullopt);
