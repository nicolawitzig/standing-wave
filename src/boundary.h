#pragma once

#include <vector>

#include "mesh.h"
#include "simulation.h"

std::vector<Particle> sampleBoundary(
    const Mesh &mesh, Scalar radius, Scalar kernelRadius, Scalar restDensity, NeighborSearch &search
);