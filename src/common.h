#pragma once

#include <Eigen/Core>
#include <array>
#include <unordered_map>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <Eigen/Geometry>

using Scalar = float;
constexpr Scalar operator""_s(long double v) {
    return static_cast<Scalar>(v);
}

using Vector3 = Eigen::Vector3<Scalar>;
using Vector3i = Eigen::Vector3i;
using MatrixX3 = Eigen::MatrixX3<Scalar>;
using MatrixX3i = Eigen::MatrixX3i;
using Transform3 = Eigen::Transform<Scalar, 3, Eigen::Affine>;

#ifdef _OPENMP
// Amortize OpenMP scheduling and barriers on small particle sets.
inline size_t workerCount(const size_t particleCount) {
    constexpr size_t particlesPerWorker = 128;
    const size_t workers = std::max(size_t { 1 }, particleCount / particlesPerWorker);
    return static_cast<int>(std::min<size_t>(workers, omp_get_max_threads()));
}
#else
inline size_t workerCount(const size_t particleCount) {
    return 1;
}
#endif
