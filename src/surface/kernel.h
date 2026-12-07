// kernel.h
// Cubic spline kernel (Monaghan 1992), 3D.
// Built from simulation parameters, no hardcoded radii:
//   particleRadius  : from the scene JSON
//   smoothingFactor : smoothing length h = smoothingFactor * particleRadius
//
// Derived: support radius R = 2 * h (cubic spline), q = r / R.
#pragma once

#include <cmath>

namespace sw {

class CubicKernel {
  public:
    CubicKernel(double particleRadius, double smoothingFactor = 2.0)
        : h_(smoothingFactor * particleRadius), R_(2 * h_), sigma_(8.0 / (3.141592653589793 * std::pow(R_, 3))) {
    }

    double smoothingLength() const {
        return h_;
    }
    double supportRadius() const {
        return R_;
    }

    double W(double r) const {
        double q = r / R_;
        double w = 0.0;
        if (q < 0)
            return 0;
        else if (0 <= q && q < 0.5)
            w = 1 - 6 * std::pow(q, 2) + 6 * std::pow(q, 3);
        else if (0.5 <= q && q < 1)
            w = 2 * std::pow(1 - q, 3);
        else if (q >= 1)
            w = 0;
        return sigma_ * w;
    }

  private:
    double h_;     // smoothing length
    double R_;     // support radius
    double sigma_; // 8 / (pi * R^3)
};

} // namespace sw