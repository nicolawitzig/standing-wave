// Side profile of the example flume in metres. Flow is along +x, y is up.
#pragma once

#include <Eigen/Core>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iterator>

namespace wave {
constexpr double width = 5.0;
constexpr double inletDepth = 0.30;
constexpr double inletSpeed = 1.8;
constexpr double weirHeight = 0.26;
constexpr double initialPoolDepth = weirHeight; // flat pool bed is at y = 0
constexpr double levelDrop = 1.0;
constexpr double inletBed = initialPoolDepth + levelDrop - inletDepth;
constexpr double poolStart = 6.6;
constexpr double poolLength = 2.4;
constexpr double outlet = poolStart + poolLength;

struct BedPoint { double x, y; };
constexpr BedPoint profile[] = {
    {0.0, inletBed}, {0.6, inletBed}, {5.0, 0.0}, // inlet deck and ramp
    {5.9, 0.0}, {6.4, 0.22}, {poolStart, 0.0},   // flat reach and kicker
    {outlet, 0.0}
};

// Slip walls. Remove only velocity directed into the bed so gravity can
// accelerate the sheet along the ramp and the kicker can turn it upwards.
inline void collide(Eigen::Vector3d& p, Eigen::Vector3d& v, double radius) {
    if (p.x() < radius) {
        p.x() = radius;
        v.x() = std::max(0.0, v.x());
    }
    if (p.z() < radius || p.z() > width - radius) {
        v.z() = p.z() < radius ? std::max(0.0, v.z()) : std::min(0.0, v.z());
        p.z() = std::clamp(p.z(), radius, width - radius);
    }
    // The outlet is open above a transverse weir that retains the tailwater.
    if (p.x() > outlet - radius && p.y() < weirHeight + radius) {
        p.x() = outlet - radius;
        v.x() = std::min(0.0, v.x());
    }
    for (std::size_t k = 1; k < std::size(profile); ++k) {
        const auto a = profile[k - 1], b = profile[k];
        if (p.x() > b.x) continue;
        const double slope = (b.y - a.y) / (b.x - a.x);
        const double height = a.y + slope * (p.x() - a.x) + radius;
        if (p.y() < height) {
            p.y() = height;
            const Eigen::Vector3d normal(-slope, 1.0, 0.0);
            v -= normal * (std::min(0.0, v.dot(normal)) / normal.squaredNorm());
        }
        break;
    }
}

// Extrude the collision profile across the channel for playback.
inline void writeMesh(const std::filesystem::path& folder) {
    std::ofstream out;
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.open(folder / "wave_channel.obj");
    auto vertices = [&](BedPoint p) {
        out << "v " << p.x << ' ' << p.y << " 0\n"
            << "v " << p.x << ' ' << p.y << ' ' << width << '\n';
    };
    for (const auto p : profile) vertices(p);
    vertices({outlet, weirHeight});
    for (std::size_t i = 0; i < std::size(profile); ++i) {
        const auto a = 2 * i + 1;
        out << "f " << a << ' ' << a + 1 << ' ' << a + 3 << ' ' << a + 2 << '\n';
    }
    out.close();
}
} // namespace wave
