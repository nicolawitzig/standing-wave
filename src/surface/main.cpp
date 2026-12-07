
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

// Your pipeline
#include "vtk_reader.h"
#include "grid.h"
#include "kernel.h"
#include "field.h"
#include "marching_cubes.h"
#include "mesh.h"
#include "mesh_writer.h"
#include "mesh_smoothing.h"

namespace fs = std::filesystem;

// ------------------------------------------------------------
// Natural sorting: frame_2.vtk comes before frame_10.vtk
// ------------------------------------------------------------

bool naturalLess(const std::string& a, const std::string& b)
{
    std::size_t i = 0;
    std::size_t j = 0;

    while (i < a.size() && j < b.size()) {

        if (std::isdigit(static_cast<unsigned char>(a[i])) &&
            std::isdigit(static_cast<unsigned char>(b[j]))) {

            std::size_t endA = i;
            std::size_t endB = j;

            while (endA < a.size() &&
                   std::isdigit(static_cast<unsigned char>(a[endA])))
                ++endA;

            while (endB < b.size() &&
                   std::isdigit(static_cast<unsigned char>(b[endB])))
                ++endB;

            // Ignore leading zeros for numeric comparison
            std::size_t startA = i;
            std::size_t startB = j;

            while (startA < endA && a[startA] == '0') ++startA;
            while (startB < endB && b[startB] == '0') ++startB;

            const std::size_t lenA = endA - startA;
            const std::size_t lenB = endB - startB;

            if (lenA != lenB)
                return lenA < lenB;

            const int cmp = a.compare(startA, lenA, b, startB, lenB);

            if (cmp != 0)
                return cmp < 0;

            i = endA;
            j = endB;
        }
        else {
            const char ca = static_cast<char>(
                std::tolower(static_cast<unsigned char>(a[i]))
            );
            const char cb = static_cast<char>(
                std::tolower(static_cast<unsigned char>(b[j]))
            );

            if (ca != cb)
                return ca < cb;

            ++i;
            ++j;
        }
    }

    return a.size() < b.size();
}

// ------------------------------------------------------------
// Find all VTK files recursively
// ------------------------------------------------------------

std::vector<fs::path> findVtkFiles(const fs::path& inputDir)
{
    std::vector<fs::path> files;

    for (const auto& entry :
         fs::recursive_directory_iterator(inputDir)) {

        if (!entry.is_regular_file())
            continue;

        if (entry.path().extension() == ".vtk")
            files.push_back(entry.path());
    }

    std::sort(
        files.begin(),
        files.end(),
        [](const fs::path& a, const fs::path& b) {
            return naturalLess(
                a.generic_string(),
                b.generic_string()
            );
        }
    );

    return files;
}

// ------------------------------------------------------------
// Process one VTK frame and export its OBJ mesh
// ------------------------------------------------------------

void processFrame(
    const fs::path& vtkPath,
    const fs::path& objPath,
    double particleRadius,
    double particleMass,
    double threshold,
    double cubeSizeFactor,
    double smoothingFactor,
    int iterations, 
    double N_HS
)
{
    const auto start = std::chrono::steady_clock::now();

    std::cout << "\nProcessing: " << vtkPath << "\n";

    // 1. Read particle data
    sw::ParticleSet particles = sw::readVtkPoints(
        vtkPath.string()
    );

    if (particles.size() == 0)
        throw std::runtime_error("VTK contains no particles");

    if (particles.densities.size() == 0)
        throw std::runtime_error("VTK contains no density array");

    if (particles.densities.size() != particles.size())
        throw std::runtime_error("Density count mismatch");

    // 2. Convert Eigen density vector to std::vector
    std::vector<double> densities(
        particles.densities.data(),
        particles.densities.data() + particles.densities.size()
    );

    // Check density values
    for (double density : densities) {
        if (!std::isfinite(density) || density <= 0.0)
            throw std::runtime_error("Invalid particle density");
    }

    // 3. Compute particle volumes
    const std::vector<double> volumes =
        sw::computeVolumes(densities, particleMass);

    // 4. Initialize cubic spline kernel
    sw::CubicKernel kernel(
        particleRadius,
        smoothingFactor
    );

    // 5. Construct grid around particle bounding box
    const double dx = cubeSizeFactor * particleRadius;

    const sw::Aabb bounds = particles.paddedBounds(
        kernel.supportRadius()
    );

    if (bounds.isEmpty())
        throw std::runtime_error("Particle bounding box is empty");

    sw::Grid grid(bounds, dx);

    std::cout << "  Particles: " << particles.size() << "\n";
    std::cout << "  Grid: "
              << grid.nx() << " x "
              << grid.ny() << " x "
              << grid.nz() << "\n";

    // 6. Compute scalar field
    sw::computeField(
        particles,
        volumes,
        kernel,
        threshold,
        grid
    );

    // 7. Extract zero isosurface using Marching Cubes
    sw::Mesh mesh;

    sw::marchingCubes(grid, mesh);

    std::cout << "  Vertices: " << mesh.numVertices() << "\n";
    std::cout << "  Triangles: " << mesh.numTriangles() << "\n";

    if (iterations > 0)
        sw::smooth_mesh(mesh, particles, kernel, volumes, N_HS, iterations);

    if (mesh.empty())
        throw std::runtime_error(
            "Marching Cubes produced an empty mesh"
        );

    // 8. Create output directory
    fs::create_directories(objPath.parent_path());

    // 9. Export OBJ
    if (!sw::writeOBJ(mesh, objPath.string()))
        throw std::runtime_error(
            "Failed to write OBJ: " + objPath.string()
        );

    const auto end = std::chrono::steady_clock::now();

    const double elapsed =
        std::chrono::duration<double>(end - start).count();

    std::cout << "  Saved: " << objPath << "\n";
    std::cout << "  Time: " << elapsed << " seconds\n";
}

// ------------------------------------------------------------
// Main
// ------------------------------------------------------------

int main(int argc, char* argv[])
{
    if (argc < 4 || argc > 9) {
        std::cerr
            << "Usage:\n"
            << "  ./surface_converter <input_dir> <output_dir> <threshold> "
            << "[cubeSizeFactor] [smoothingFactor] [maxFrames] [iterations] [N_HS]\n"
            << "  maxFrames = 0 converts all frames (default)\n\n"
            << "Example:\n"
            << "  ./surface_converter ./vtk_frames ./obj_frames "
            << "0.5 0.5 2.0\n";

        return 1;
    }

    try {

        // Input/output directories
        const fs::path inputDir = argv[1];
        const fs::path outputDir = argv[2];

        // Reconstruction parameters
        const double threshold = std::stod(argv[3]);

        const double cubeSizeFactor =
            argc >= 5 ? std::stod(argv[4]) : 0.5;

        const double smoothingFactor =
            argc >= 6 ? std::stod(argv[5]) : 2.0;

        // Frame limit (0 = all frames)
        const long long maxFramesInput =
            argc >= 7 ? std::stoll(argv[6]) : 0;

        const int iterations =
            argc >= 8 ? std::stod(argv[7]) : 0;
        
        const double N_HS =
            argc >= 9 ? std::stod(argv[8]) : 13;


        if (maxFramesInput < 0)
            throw std::runtime_error("maxFrames must be 0 or positive");

        const auto maxFrames = static_cast<std::size_t>(maxFramesInput);

        // Validate input directory
        if (!fs::exists(inputDir) || !fs::is_directory(inputDir))
            throw std::runtime_error("Invalid input directory");

        // Read particle parameters written by the simulation
        double particleRadius = 0.0;
        double particleMass = 0.0;
        std::ifstream params(inputDir / "params.txt");
        if (!(params >> particleRadius >> particleMass))
            throw std::runtime_error("Cannot read params.txt in input directory");

        // Validate parameters
        if (!std::isfinite(particleRadius) || particleRadius <= 0.0 ||
            !std::isfinite(particleMass) || particleMass <= 0.0 ||
            !std::isfinite(threshold) ||
            !std::isfinite(cubeSizeFactor) || cubeSizeFactor <= 0.0 ||
            !std::isfinite(smoothingFactor) || smoothingFactor <= 0.0)
            throw std::runtime_error("Invalid simulation parameters");

        // Find and sort frames
        std::vector<fs::path> files =
            findVtkFiles(inputDir);

        if (maxFrames > 0 && files.size() > maxFrames) {
            files.resize(maxFrames);
        }

        if (files.empty())
            throw std::runtime_error("No VTK files found");

        std::cout << "====================================\n";
        std::cout << "  VTK -> OBJ Surface Reconstruction\n";
        std::cout << "====================================\n";

        std::cout << "Input:            " << inputDir << "\n";
        std::cout << "Output:           " << outputDir << "\n";
        std::cout << "Frames:           " << files.size() << "\n";
        std::cout << "Particle radius:  " << particleRadius << "\n";
        std::cout << "Particle mass:    " << particleMass << "\n";
        std::cout << "Threshold:        " << threshold << "\n";
        std::cout << "Cube size factor: " << cubeSizeFactor << "\n";
        std::cout << "Smoothing factor: " << smoothingFactor << "\n";
        std::cout << "Iterations:       "<< iterations << "\n";
        std::cout << "N_HS:             " << N_HS << "\n";

        std::size_t successful = 0;
        std::size_t failed = 0;

        const auto totalStart = std::chrono::steady_clock::now();

        #pragma omp parallel for schedule(dynamic, 1) reduction(+:successful, failed)
        for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(files.size()); ++i) {
            try {
                fs::path relativePath = fs::relative(files[i], inputDir);
                relativePath.replace_extension(".obj");

                processFrame(files[i], outputDir / relativePath,
                            particleRadius, particleMass, threshold,
                            cubeSizeFactor, smoothingFactor, iterations, N_HS);
                ++successful;
            }
            catch (const std::exception& e) {
                ++failed;
                #pragma omp critical(log)
                std::cerr << "ERROR processing " << files[i] << ":\n" << e.what() << "\n";
            }
        }

        const auto totalEnd = std::chrono::steady_clock::now();

        const double totalTime =
            std::chrono::duration<double>(
                totalEnd - totalStart
            ).count();

        std::cout << "\n====================================\n";
        std::cout << "           SUMMARY\n";
        std::cout << "====================================\n";

        std::cout << "Total frames: " << files.size() << "\n";
        std::cout << "Successful:   " << successful << "\n";
        std::cout << "Failed:       " << failed << "\n";
        std::cout << "Total time:   " << totalTime << " seconds\n";

        return failed == 0 ? 0 : 2;

    }
    catch (const std::exception& e) {

        std::cerr << "Fatal error: " << e.what() << "\n";
        return 1;

    }
}
