#pragma once

#include "mesh.h"
#include "simulation.h"

namespace wintiwelle {
constexpr Scalar inletSpeed = 1.8f;
constexpr Scalar inletX = 16.0f;

Mesh channelMesh();
Scalar seedPool(std::vector<Particle>& fluid, size_t count, Scalar restDensity);
void emitLayer(std::vector<Particle>& particles, size_t fluidCount, Scalar spacing, Scalar restDensity);
bool outside(const Particle& particle);
}
