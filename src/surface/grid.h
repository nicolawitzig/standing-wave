// grid.h
// Regular 3D grid of scalar values (the field Φ lives on its points).
// The converter uses a padded bounding box and one particle radius per cell.
#pragma once

#include "particle_set.h" // Vec3, Aabb
#include <algorithm>
#include <cmath>
#include <vector>

namespace sw {

class Grid {
public:
    Grid() : origin_(Eigen::Vector3d::Zero()), dx_(1.0), nx_(0), ny_(0), nz_(0) {} //default constructor 

    Grid(const Aabb& box, double dx):
    // Snap down to a multiple of dx, so all frames share one lattice.
    origin_(((box.min() / dx).array().floor() * dx).matrix()),
    dx_(dx),
    nx_(int(std::ceil((box.max().x() - origin_.x()) / dx_)) + 1),
    ny_(int(std::ceil((box.max().y() - origin_.y()) / dx_)) + 1),
    nz_(int(std::ceil((box.max().z() - origin_.z()) / dx_)) + 1),
    values_(std::size_t(nx_) * ny_ * nz_, 0.0)
    {}
    // sizes
    int nx() const {
        return nx_;
    } // #x-gridpoints
    int ny() const {
        return ny_;
    } // #y-gridpoints
    int nz() const {
        return nz_;
    } // #z-gridpoints
    double dx() const {
        return dx_;
    }
    const Eigen::Vector3d origin() const {
        return origin_;
    }

    // indexing: (i,j,k) -> flat index into values_
    std::size_t idx(int i, int j, int k) const {
        return i * ny_ * nz_ + j * nz_ + k;
    }

    // grid index -> world position
    Eigen::Vector3d position(int i, int j, int k) const {
        return Eigen::Vector3d{origin_.x() + i * dx_, origin_.y() + j * dx_, origin_.z() + k * dx_};
    }

    // value access
    double &at(int i, int j, int k) {
        return values_[idx(i, j, k)];
    }
    double at(int i, int j, int k) const {
        return values_[idx(i, j, k)];
    }

    // index range of grid points within distance R of position p, clamped to the grid
    // (used by the scatter loop)
    void indexRange(const Eigen::Vector3d &p, double R, int lo[3], int hi[3]) const {
        lo[0] = std::clamp(int(std::ceil((p.x() - origin_.x() - R) / dx_)), 0, nx_ - 1);
        lo[1] = std::clamp(int(std::ceil((p.y() - origin_.y() - R) / dx_)), 0, ny_ - 1);
        lo[2] = std::clamp(int(std::ceil((p.z() - origin_.z() - R) / dx_)), 0, nz_ - 1);
        hi[0] = std::clamp(int(std::floor((p.x() - origin_.x() + R) / dx_)), 0, nx_ - 1);
        hi[1] = std::clamp(int(std::floor((p.y() - origin_.y() + R) / dx_)), 0, ny_ - 1);
        hi[2] = std::clamp(int(std::floor((p.z() - origin_.z() + R) / dx_)), 0, nz_ - 1);
    }

    // range used for neighbour aggregate in mesh smoothing
    void cellRange(const Eigen::Vector3d& p, double R, int lo[3], int hi[3]) const {
        lo[0] = std::clamp(int(std::floor((p.x() - origin_.x() - R) / dx_)), 0, nx_-1);
        lo[1] = std::clamp(int(std::floor((p.y() - origin_.y() - R) / dx_)), 0, ny_-1);
        lo[2] = std::clamp(int(std::floor((p.z() - origin_.z() - R) / dx_)), 0, nz_-1);
        hi[0] = std::clamp(int(std::floor((p.x() - origin_.x() + R) / dx_)), 0, nx_-1);
        hi[1] = std::clamp(int(std::floor((p.y() - origin_.y() + R) / dx_)), 0, ny_-1);
        hi[2] = std::clamp(int(std::floor((p.z() - origin_.z() + R) / dx_)), 0, nz_-1);
    }

private:
    Eigen::Vector3d origin_;
    double dx_;
    int nx_, ny_, nz_;
    std::vector<double> values_; // size nx*ny*nz, initialised to 0
};

} // namespace sw
