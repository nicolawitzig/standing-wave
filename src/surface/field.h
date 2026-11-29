// field.h
#pragma once

#include <vector>
#include "grid.h"
#include "kernel.h"
#include "vtk_reader.h"

namespace sw {

// V_j = m / rho_j, one per particle. The mass comes from the simulation, not a typed-in number.
inline std::vector<double> computeVolumes(const std::vector<double>& densities, double particleMass){
    std::vector<double> volumes;
    for (double density : densities) volumes.push_back(particleMass/density);
    return volumes;
}

inline void computeField(const ParticleSet&          particles,
                  const std::vector<double>&  volumes,   // volumes[j] belongs to positions[j]
                  const CubicKernel&          kernel,
                  double                      threshold,
                  Grid&                       grid){

    for (size_t i = 0; i < grid.nx(); i++){
        for (size_t j = 0; j < grid.ny(); j++){
            for (size_t k = 0; k < grid.nz(); k++){
                grid.at(i,j,k) -= threshold;
            }
        }
    }
    for (size_t i = 0; i < particles.positions.cols(); i++){
        int hi[3]; int lo[3];
        grid.indexRange(particles.positions.col(i), kernel.supportRadius(), lo, hi);
        for (int a = lo[0]; a <= hi[0]; a++){
            for (int b = lo[1]; b <= hi[1]; b++){
                for (int c = lo[2]; c <= hi[2]; c++){
                    double r = (particles.positions.col(i) - grid.position(a,b,c)).norm(); 
                    grid.at(a,b,c) += volumes[i] * kernel.W(r);
                }
            }
        }
    }

}

}  // namespace sw