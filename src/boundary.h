#pragma once

#include <vector>

#include "common.h"
#include "mesh.h"

std::vector<Particle> sampleBoundary(const Mesh &mesh, Scalar radius, Scalar kernelRadius, Scalar restDensity);