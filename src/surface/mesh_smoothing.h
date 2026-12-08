#pragma once

#include <vector>

#include "simulation.h"
#include "triangle_mesh.h"
#include "particle_set.h"

namespace sw {

// Weighted Laplacian smoothing of `mesh`, with weights from particle neighbor counts.
void smooth_mesh(Triangle_Mesh& mesh, const ParticleSet& particles, const double supportRadius,
                 const std::vector<double>& volumes, double N_HS, int iterations);

} // namespace sw