// vtk_reader.h
// Reader for legacy VTK particle files as written by SPlisHSPlasH:
//
//   # vtk DataFile Version 4.1
//   <title line>
//   BINARY                       (or ASCII)
//   DATASET UNSTRUCTURED_GRID
//   POINTS n float               + n*3 values
//   CELLS n m                    + m ints
//   CELL_TYPES n                 + n ints
//   POINT_DATA n
//   SCALARS id unsigned_int 1    + LOOKUP_TABLE <name> + n values
//   FIELD FieldData k            then k arrays:  name comps n type  + n*comps values
//     density 1 n float
//     velocity 3 n float
//
// Binary legacy VTK stores numbers big-endian. The file is parsed by keyword:
// each header line says how many bytes follow, so every block can be read or skipped
// exactly. Header lines are only read at block boundaries (binary data may contain
// bytes that look like newlines).
//
// Eigen version: particle data is stored as 3 x n column-major matrices, so each
// column is one particle (x, y, z) and the memory layout matches the interleaved
// layout of the VTK file.
#pragma once
 
#include <string>
 
#include "particle_set.h"
 
namespace sw {
 
// Read a legacy VTK particle file. Throws std::runtime_error on failure.
ParticleSet readVtkPoints(const std::string &path);
 
} // namespace sw
 