#pragma once

#include "scene.h"

#include <map>

enum class ScenePreset {
    Cube
};

const std::map<std::string, ScenePreset> ScenePresets {
    { "cube", ScenePreset::Cube }
};

[[nodiscard]] Scene setupScene(ScenePreset preset);