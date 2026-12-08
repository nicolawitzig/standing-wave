#pragma once
 
#include <Eigen/Core>
#include <Eigen/Geometry>
 
namespace sw {
 
// Axis-aligned bounding box. The marching cubes grid is built from this.
using Aabb = Eigen::AlignedBox3d;
 
struct ParticleSet {
    Eigen::Matrix3Xd positions;  // 3 x n, one column per particle
    Eigen::VectorXd densities;   // size 0 if the file has no "density" array
    Eigen::Matrix3Xd velocities; // 3 x 0 if the file has no "velocity" array
 
    Eigen::Index size() const {
        return positions.cols();
    }
 
    // Empty box (isEmpty() == true) if there are no particles.
    Aabb bounds() const {
        Aabb b; // default-constructed AlignedBox is empty
        if (positions.cols() > 0) {
            b.extend(positions.rowwise().minCoeff());
            b.extend(positions.rowwise().maxCoeff());
        }
        return b;
    }
 
    // Bounds grown by `pad` on every side. For the reconstruction use
    // pad = kernel support radius: the field is non-zero up to that distance
    // outside the outermost particles, so the grid must cover it.
    Aabb paddedBounds(double pad) const {
        Aabb b = bounds();
        if (b.isEmpty())
            return b;
        const Eigen::Vector3d p = Eigen::Vector3d::Constant(pad);
        return Aabb(b.min() - p, b.max() + p);
    }
};
 
} // namespace sw
 