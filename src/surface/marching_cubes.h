// marching_cubes.h
// Extract the surface Φ = 0 from a Grid as a triangle Mesh.
//
// The threshold is already folded into the grid by computeField (it holds
// Σ V·W − threshold), so the isolevel here is simply 0.
//
// Overview, per cell (i,j,k) with 0 <= i < nx-1, 0 <= j < ny-1, 0 <= k < nz-1:
//   1. read the 8 corner values (corner c is at (i,j,k) + mc::kCornerOffset[c])
//   2. build the 8-bit case index
//   3. if the case is 0 or 255 there is no surface: skip the cell
//   4. for each edge the surface crosses (mc::EdgeTable), compute the crossing point
//      by linear interpolation between the edge's two corner positions
//   5. read mc::kTriTable[caseIndex] three edges at a time (until -1); each triple
//      becomes one triangle made from the crossing points of those three edges
#pragma once
 
#include "grid.h"
#include "triangle_mesh.h"
 
namespace sw {
 
// Run marching cubes on the whole grid and append the result to `mesh`.
void marchingCubes(const Grid& grid, Triangle_Mesh& mesh);
 
} // namespace sw
 