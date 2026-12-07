#pragma once

#include "common.h"

#include <numbers>

// cubic-spline kernel, equation 4 in the paper
inline Scalar cubicSplineKernel(const Vector3 &r, const Scalar h) {
    const Scalar q = r.norm() / h;

    // normalization factor for 3 dimensions
    const Scalar sigma = 8.0 / (std::numbers::pi * h * h * h);

    if (q <= 0.5)
        return sigma * (1.0 + 6.0 * (q * q * q - q * q));
    if (q < 1.0)
        return sigma * 2.0 * std::pow(1.0 - q, 3);
    return 0.0;
}