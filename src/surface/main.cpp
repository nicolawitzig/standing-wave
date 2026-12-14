// Convert VTK particle frames to binary playback meshes.
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <omp.h>
#include <stdexcept>
#include <string>
#include <vector>

#include "field.h"
#include "grid.h"
#include "marching_cubes.h"
#include "mesh_smoothing.h"
#include "triangle_mesh.h"
#include "playback.h"
#include "particle_set.h"
#include "vtk_reader.h"

namespace fs = std::filesystem;

namespace {

struct Params {
    double particleRadius = 0.0;
    double particleMass = 0.0;
};

bool isDigit(char c) {
    return std::isdigit(static_cast<unsigned char>(c)) != 0;
}

// Natural, case-insensitive order: frame_2 comes before frame_10.
bool naturalLess(const std::string &a, const std::string &b) {
    std::size_t i = 0, j = 0;
    while (i < a.size() && j < b.size()) {
        if (isDigit(a[i]) && isDigit(b[j])) {
            std::size_t endA = i, endB = j;
            while (endA < a.size() && isDigit(a[endA])) ++endA;
            while (endB < b.size() && isDigit(b[endB])) ++endB;

            // Skip leading zeros, then the longer number is the larger one.
            while (i < endA && a[i] == '0') ++i;
            while (j < endB && b[j] == '0') ++j;
            if (endA - i != endB - j)
                return endA - i < endB - j;

            const int cmp = a.compare(i, endA - i, b, j, endB - j);
            if (cmp != 0)
                return cmp < 0;
            i = endA;
            j = endB;
        } else {
            const int ca = std::tolower(static_cast<unsigned char>(a[i++]));
            const int cb = std::tolower(static_cast<unsigned char>(b[j++]));
            if (ca != cb)
                return ca < cb;
        }
    }
    return a.size() < b.size();
}

// All .vtk files below inputDir, in natural order.
std::vector<fs::path> findVtkFiles(const fs::path &inputDir) {
    std::vector<fs::path> files;
    for (const auto &entry : fs::recursive_directory_iterator(inputDir)) {
        if (entry.is_regular_file() && entry.path().extension() == ".vtk")
            files.push_back(entry.path());
    }
    std::sort(files.begin(), files.end(), [](const fs::path &a, const fs::path &b) {
        return naturalLess(a.generic_string(), b.generic_string());
    });
    return files;
}

bool isPositive(double x) {
    return std::isfinite(x) && x > 0.0;
}

Params readParams(const fs::path &inputDir) {
    Params p;
    std::ifstream file(inputDir / "params.txt");
    if (!(file >> p.particleRadius >> p.particleMass))
        throw std::runtime_error("Cannot read params.txt in input directory");

    if (!isPositive(p.particleRadius) || !isPositive(p.particleMass))
        throw std::runtime_error("Invalid simulation parameters");
    return p;
}

// Redraws a single-line bar, e.g. [#########.....................] 30/101
void printProgress(std::size_t done, std::size_t total) {
    constexpr std::size_t width = 30;
    const std::size_t filled = width * done / total;
    std::cout << "\r[" << std::string(filled, '#') << std::string(width - filled, '.') << "] "
              << done << "/" << total << std::flush;
}

void processFrame(const fs::path &vtkPath, const fs::path &meshPath, const Params &p) {
    const sw::ParticleSet particles = sw::readVtkPoints(vtkPath.string());
    if (particles.size() == 0)
        throw std::runtime_error("VTK contains no particles");
    if (particles.densities.size() == 0)
        throw std::runtime_error("VTK contains no density array");

    const std::vector<double> densities(particles.densities.data(),
                                        particles.densities.data() + particles.densities.size());
    if (!std::all_of(densities.begin(), densities.end(), isPositive))
        throw std::runtime_error("Invalid particle density");

    const std::vector<double> volumes = sw::computeVolumes(densities, p.particleMass);
    const double supportRadius = 4.0 * p.particleRadius; // Two particle spacings.
    constexpr double threshold = 0.5;
    sw::Grid grid(particles.paddedBounds(supportRadius), p.particleRadius);
    sw::computeField(particles, volumes, supportRadius, threshold, grid);

    sw::Triangle_Mesh mesh;
    sw::marchingCubes(grid, mesh);
    if (mesh.empty())
        throw std::runtime_error("Marching Cubes produced an empty mesh");

    // Smooth the fluid surface before the playback writer computes normals.
    sw::smooth_mesh(mesh, particles, supportRadius, volumes, /*N_HS=*/13.0, /*iterations=*/10);

    fs::create_directories(meshPath.parent_path());
    playback::writeMesh(mesh, meshPath);
}

} // namespace

int main(int argc, char *argv[]) {
    if (argc != 3) {
        std::cerr << "Usage: surface_converter <input_dir> <output_dir>\n";
        return 1;
    }

    try {
        const fs::path inputDir = argv[1];
        const fs::path outputDir = argv[2];
        if (!fs::is_directory(inputDir))
            throw std::runtime_error("Invalid input directory");

        const Params params = readParams(inputDir);
        const auto files = findVtkFiles(inputDir);
        if (files.empty())
            throw std::runtime_error("No VTK files found");

        fs::create_directories(outputDir);
        if (!fs::is_empty(outputDir))
            throw std::runtime_error("Choose an empty playback folder to avoid mixing frames");
        playback::writeScene(inputDir, outputDir);

        std::cout << "Converting " << files.size() << " frames to .swm: " << inputDir << " -> " << outputDir << "\n";

        const auto start = std::chrono::steady_clock::now();
        std::size_t failed = 0;
        std::size_t done = 0;
        printProgress(done, files.size());

        // Limit memory use because each frame needs its own dense 3D grid.
        const int workers = std::min(omp_get_max_threads(), 6);
#pragma omp parallel for num_threads(workers) schedule(dynamic, 1) reduction(+ : failed)
        for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(files.size()); ++i) {
            try {
                fs::path meshPath = outputDir / files[i].lexically_relative(inputDir);
                meshPath.replace_extension(".swm");
                processFrame(files[i], meshPath, params);
            } catch (const std::exception &e) {
                ++failed;
#pragma omp critical(log)
                std::cerr << "\nERROR processing " << files[i] << ": " << e.what() << "\n";
            }
#pragma omp critical(log)
            printProgress(++done, files.size());
        }
        std::cout << "\n";

        const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
        std::cout << "Done: " << files.size() - failed << " succeeded, " << failed << " failed, "
                  << elapsed.count() << " s\n";
        return failed == 0 ? 0 : 2;
    } catch (const std::exception &e) {
        std::cerr << "Fatal error: " << e.what() << "\n";
        return 1;
    }
}
