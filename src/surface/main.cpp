// surface_converter: turn a directory of VTK particle frames into OBJ surface meshes.
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "field.h"
#include "grid.h"
#include "marching_cubes.h"
#include "triangle_mesh.h"
#include "mesh_smoothing.h"
#include "triangle_mesh_writer.h"
#include "particle_set.h"
#include "vtk_reader.h"

namespace fs = std::filesystem;

namespace {

struct Params {
    double particleRadius = 0.0;
    double particleMass = 0.0;
    double threshold = 0.0;
    double cubeSizeFactor = 0.5;
    double smoothingFactor = 2.0;
    int iterations = 0;
    double N_HS = 13.0;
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

// Command line values, plus the particle radius and mass from params.txt.
Params readParams(int argc, char *argv[], const fs::path &inputDir) {
    Params p;
    p.threshold = std::stod(argv[3]);
    if (argc > 4) p.cubeSizeFactor = std::stod(argv[4]);
    if (argc > 5) p.smoothingFactor = std::stod(argv[5]);
    if (argc > 7) p.iterations = std::stoi(argv[7]);
    if (argc > 8) p.N_HS = std::stod(argv[8]);

    std::ifstream file(inputDir / "params.txt");
    if (!(file >> p.particleRadius >> p.particleMass))
        throw std::runtime_error("Cannot read params.txt in input directory");

    if (!isPositive(p.particleRadius) || !isPositive(p.particleMass) || !std::isfinite(p.threshold) ||
        !isPositive(p.cubeSizeFactor) || !isPositive(p.smoothingFactor) || !isPositive(p.N_HS))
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

void processFrame(const fs::path &vtkPath, const fs::path &objPath, const Params &p) {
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
    const double supportRadius = 2.0 * p.smoothingFactor * p.particleRadius;

    sw::Grid grid(particles.paddedBounds(supportRadius), p.cubeSizeFactor * p.particleRadius);
    sw::computeField(particles, volumes, supportRadius, p.threshold, grid);

    sw::Triangle_Mesh mesh;
    sw::marchingCubes(grid, mesh);
    if (mesh.empty())
        throw std::runtime_error("Marching Cubes produced an empty mesh");
    if (p.iterations > 0)
        sw::smooth_mesh(mesh, particles, supportRadius, volumes, p.N_HS, p.iterations);

    fs::create_directories(objPath.parent_path());
    if (!sw::writeOBJ(mesh, objPath.string()))
        throw std::runtime_error("Failed to write OBJ: " + objPath.string());
}

} // namespace

int main(int argc, char *argv[]) {
    if (argc < 4 || argc > 9) {
        std::cerr << "Usage: surface_converter <input_dir> <output_dir> <threshold> "
                     "[cubeSizeFactor] [smoothingFactor] [maxFrames (0 = all)] [iterations] [N_HS]\n";
        return 1;
    }

    try {
        const fs::path inputDir = argv[1];
        const fs::path outputDir = argv[2];
        if (!fs::is_directory(inputDir))
            throw std::runtime_error("Invalid input directory");

        const Params params = readParams(argc, argv, inputDir);
        const long long maxFrames = argc > 6 ? std::stoll(argv[6]) : 0;
        if (maxFrames < 0)
            throw std::runtime_error("maxFrames must be 0 or positive");

        std::vector<fs::path> files = findVtkFiles(inputDir);
        if (files.empty())
            throw std::runtime_error("No VTK files found");
        if (maxFrames > 0 && files.size() > static_cast<std::size_t>(maxFrames))
            files.resize(static_cast<std::size_t>(maxFrames));

        std::cout << "Converting " << files.size() << " frames: " << inputDir << " -> " << outputDir << "\n";

        const auto start = std::chrono::steady_clock::now();
        std::size_t failed = 0;
        std::size_t done = 0;
        printProgress(done, files.size());

#pragma omp parallel for schedule(dynamic, 1) reduction(+ : failed)
        for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(files.size()); ++i) {
            try {
                fs::path objPath = outputDir / fs::relative(files[i], inputDir);
                objPath.replace_extension(".obj");
                processFrame(files[i], objPath, params);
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