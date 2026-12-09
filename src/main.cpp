#include "boundary.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <iostream>
#include <numbers>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <imgui.h>
#include <polyscope/point_cloud.h>
#include <polyscope/polyscope.h>
#include <polyscope/surface_mesh.h>
#include <polyscope/view.h>

#include "common.h"
#include "gpu_pressure/gpu.h"
#include "mesh.h"
#include "simulation.h"
#include "wintiwelle.h"

#include "vtk.h"
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>

// TODO figure out why this diverges
constexpr bool UseDensityCorrection = false;

constexpr Scalar Pi = std::numbers::pi_v<Scalar>;
Scalar g_spacing = 0.1;                       // metres; configured once from the initial particle count
constexpr Scalar RestDensity = 1000.0;        // kg / m^3
Scalar g_h = 2.0 * g_spacing;                 // kernel support radius, metres
constexpr Scalar Viscosity = 0.01;            // kinematic viscosity, m^2 / s
constexpr Scalar MaxDt = 0.001;               // upper limit for the CFL time step
constexpr Scalar DensityTolerance = 0.001;    // average excess density / restDensity
constexpr Scalar DivergenceTolerance = 0.001; // average positive density rate / restDensity, 1/s
constexpr int MaxIterations = 100;
constexpr Scalar BoxSize = 1.2;      // metres, same extent along each axis
constexpr Scalar LedgeHeight = 0.65; // waterfall platform, metres
constexpr Scalar LedgeEnd = 0.45;    // water flows toward +x, then falls here
constexpr Scalar InletSpeed = 0.7;   // metres per second

// inlet layer for waterfall example
void emitWaterfallLayer(std::vector<Particle> &particles, const int rows, const int columns) {
    const Scalar mass = RestDensity * g_spacing * g_spacing * g_spacing;
    for (int y = 0; y < rows; ++y) {
        for (int z = 0; z < columns; ++z) {
            const Vector3 position(
                g_spacing / 2.0,
                LedgeHeight + g_spacing / 2.0 + y * g_spacing,
                0.2 + g_spacing / 2.0 + z * g_spacing
            );
            bool occupied = false;
            for (const Particle &p : particles) {
                if ((p.position - position).norm() < 0.8 * g_spacing)
                    occupied = true;
            }
            if (!occupied)
                particles.push_back({position, Vector3(InletSpeed, 0.0, 0.0), mass});
        }
    }
}

// Gradient with respect to r = x_i - x_j, this is the same as with respect to x_i
Vector3 kernelGradient(const Vector3 &r, const Scalar h) {
    const Scalar distance = r.norm();
    const Scalar q = distance / h;
    if (distance == 0.0 || q >= 1.0)
        return Vector3::Zero();

    // normalization factor for 3 dimensions
    const Scalar sigma = 8.0 / (Pi * h * h * h);
    const Scalar derivative = (q <= 0.5) ? 18.0 * q * q - 12.0 * q : -6.0 * (1.0 - q) * (1.0 - q);
    return (sigma * derivative / h) * (r / distance);
}

// Rebuild after motion, emission, or removal; reuse neighbours during pressure solves.
void updateDensityAndFactor(std::vector<Particle> &particles, NeighborSearch &search) {
    gpuPressure().invalidateGeometry();
    search.findNeighbors(particles, g_h, false);
    for (Particle &i : particles) {
        if (i.isBoundary) {
            i.density = RestDensity;
            continue;
        }
        if (UseDensityCorrection) {
            Vector3 boundaryGradientSum = Vector3::Zero();
            Vector3 fluidGradientSum = Vector3::Zero();
            Vector3 boundaryMassGradientSum = Vector3::Zero();
            Vector3 fluidMassGradientSum = Vector3::Zero();
            Scalar squaredGradientSum = 0.0;

            i.density = 0.0;
            for (const size_t index : i.neighbors) {
                const Particle &j = particles[index];
                const Vector3 r = i.position - j.position;
                i.density += j.mass * cubicSplineKernel(r, g_h);

                const Vector3 gradient = kernelGradient(i.position - j.position, g_h);
                const Vector3 massGradient = j.mass * gradient;
                if (j.isBoundary) {
                    boundaryGradientSum += gradient;
                    boundaryMassGradientSum += massGradient;
                } else {
                    fluidGradientSum += gradient;
                    fluidMassGradientSum += massGradient;
                    squaredGradientSum += massGradient.squaredNorm();
                }
            }

            const Scalar boundaryGradNormSqr = boundaryGradientSum.squaredNorm();
            const Scalar gamma2 =
                boundaryGradNormSqr > 1e-12f ? -fluidGradientSum.dot(boundaryGradientSum) / boundaryGradNormSqr : 0;

            const Vector3 massGradientSum = fluidMassGradientSum + 2 * gamma2 * boundaryMassGradientSum;
            const Scalar denominator = massGradientSum.squaredNorm() + squaredGradientSum;
            // Isolated particles cannot support a pressure correction.
            i.factor = denominator > 1e-12f ? i.density * i.density / denominator : 0.0;
        } else {
            Vector3 gradientSum = Vector3::Zero();
            Scalar squaredGradientSum = 0.0;

            i.density = 0.0;
            for (const size_t index : i.neighbors) {
                const Particle &j = particles[index];
                const Vector3 r = i.position - j.position;
                i.density += j.mass * cubicSplineKernel(r, g_h);

                const Vector3 gradient = kernelGradient(i.position - j.position, g_h);
                const Vector3 massGradient = j.mass * gradient;
                gradientSum += gradient;
                squaredGradientSum += massGradient.squaredNorm();

            }
            const Scalar denominator = gradientSum.squaredNorm() + squaredGradientSum;
            i.factor = denominator > 1e-12f ? i.density * i.density / denominator : 0.0;
        }
    }
}

// positive means neighbours are moving together (compression), Equation 80.
Scalar densityRate(const Particle &i, const std::vector<Particle> &particles) {
    Scalar rate = 0.0;
    for (const size_t index : i.neighbors) {
        const Particle &j = particles[index];
        rate += j.mass * (i.velocity - j.velocity).dot(kernelGradient(i.position - j.position, g_h));
    }
    return rate;
}

// Algorithms 5 and 4 share the correction loop, only their source term differs,
// correctDensity bool switches between the algorithms , true => predicted density error, false => density time
// derivative.
SolverInfo solvePressureCPU(std::vector<Particle> &particles, const Scalar dt, const bool correctDensity) {
    SolverInfo info;
    if (particles.empty())
        return info;

    const int workers = workerCount(particles.size());

    const int minIterations = correctDensity ? 2 : 1;
    const Scalar tolerance = correctDensity ? DensityTolerance : DivergenceTolerance;
    while (true) {
        Scalar totalError = 0;
        // Compute ALL pressures before changing ANY velocity.
        size_t numFluidParticles = 0;
#pragma omp parallel for schedule(static) num_threads(workers) if (workers > 1) reduction(+:totalError,numFluidParticles)
        for (Particle &i : particles) {
            if (i.isBoundary)
                continue;

            const Scalar rate = densityRate(i, particles);
            const Scalar residual = correctDensity ? i.density + dt * rate - RestDensity // Equation 82
                                                   : rate;                               // Equation 80
            // Free-surface choice: correct compression only, avoiding attraction.
            const Scalar error = std::max<Scalar>(residual, 0.0);
            totalError += error / RestDensity;
            const Scalar scale = correctDensity ? dt * dt : dt;
            i.pressure = error * i.factor / scale; // Equation 81 or 79

            ++numFluidParticles;
        }
        if (!numFluidParticles) return info;
        info.error = totalError / numFluidParticles;
        if (info.iterations >= minIterations && info.error <= tolerance)
            break;
        if (info.iterations >= MaxIterations)
            break; // report residual even if unsolved

        // Symmetric pressure gradient. Pressures and positions are fixed here,
        // so each velocity can be updated without affecting another correction.
#pragma omp parallel for schedule(static) num_threads(workers) if (workers > 1)
        for (Particle &i : particles) {
            if (i.isBoundary)
                continue;

            Vector3 acceleration = Vector3::Zero();

            if (UseDensityCorrection) {
                Vector3 boundaryGradientSum = Vector3::Zero();
                Vector3 boundaryMassGradientSum = Vector3::Zero();
                Vector3 fluidGradientSum = Vector3::Zero();
                for (const size_t index : i.neighbors) {
                    const Particle &j = particles[index];
                    const Vector3 gradient = kernelGradient(i.position - j.position, g_h);
                    if (j.isBoundary) {
                        boundaryGradientSum += gradient;
                        boundaryMassGradientSum += j.mass * gradient;
                    } else {
                        fluidGradientSum += gradient;
                        acceleration -= j.mass *
                                        (i.pressure / (i.density * i.density) + j.pressure / (j.density * j.density)) *
                                        gradient;
                    }
                }

                const Scalar boundaryGradNormSqr = boundaryGradientSum.squaredNorm();
                const Scalar gamma2 =
                    boundaryGradNormSqr > 1e-12 ? -fluidGradientSum.dot(boundaryGradientSum) / boundaryGradNormSqr : 0;
                acceleration -= gamma2 * i.pressure * 2 * boundaryMassGradientSum / (i.density * i.density);
            } else {
                for (const size_t index : i.neighbors) {
                    const Particle &j = particles[index];
                    const Vector3 gradient = kernelGradient(i.position - j.position, g_h);
                    acceleration -= j.mass *
                                    (i.pressure / (i.density * i.density) + j.pressure / (j.density * j.density)) *
                                    gradient;
                }
            }

            i.velocity += dt * acceleration;

            if (!acceleration.allFinite()) {
                std::cout << "Invalid acceleration\n";
            }
            if (i.velocity.norm() > 1e5) {
                std::cout << "Invalid velocity" << std::endl;
            }
        }
        ++info.iterations;
    }
    return info;
}

// Simple collision approximation, reset velocities pushing particles out through the border
void collideWithBox(Particle &i) {
    for (int axis = 0; axis < 3; ++axis) {
        if (i.position[axis] < g_spacing / 2.0) {
            i.position[axis] = g_spacing / 2.0;
            i.velocity[axis] = std::max<Scalar>(i.velocity[axis], 0.0);
        }
        if (i.position[axis] > BoxSize - g_spacing / 2.0) {
            i.position[axis] = BoxSize - g_spacing / 2.0;
            i.velocity[axis] = std::min<Scalar>(i.velocity[axis], 0.0);
        }
    }
}

// Both DFSPH solves (Algorithms 4 and 5) use the same backend.
SolverInfo solvePressure(std::vector<Particle> &particles, const Scalar dt, bool correctDensity) {
    SolverInfo info;
    if (particles.empty())
        return info;
#ifdef SPH_GPU
    if (gpuPressure().solve(
            particles,
            g_h,
            dt,
            RestDensity,
            correctDensity,
            correctDensity ? DensityTolerance : DivergenceTolerance,
            MaxIterations,
            info
        ))
        return info;
#endif
    return solvePressureCPU(particles, dt, correctDensity);
}

// Algorithm 6. Returns the time advanced by this step.
Scalar step(
    std::vector<Particle> &particles, SolverInfo &densityInfo, SolverInfo &divergenceInfo, NeighborSearch &search, bool wave, size_t boundaryCount
) {
    int workers = workerCount(particles.size());

    Scalar maxSpeed = 0.0;
#pragma omp parallel for schedule(static) num_threads(workers) if (workers > 1) reduction(max:maxSpeed)
    for (Particle &i : particles) {
        if (i.isBoundary)
            continue;

        i.acceleration = Vector3(0.0, -9.81, 0.0);
        // i.acceleration = Vector3(0.0, 0.0, 0.0);
        for (const size_t index : i.neighbors) {
            const Particle &j = particles[index];
            if (j.isBoundary)
                continue;

            const Vector3 r = i.position - j.position;
            const Scalar distance = r.norm();
            if (distance == 0.0 || distance >= g_h)
                continue;
            // Viscosity coefficient times the velocity Laplacian (Equation 23).
            i.acceleration -= 2.0 * Viscosity * (j.mass / j.density) * (i.velocity - j.velocity) *
                              kernelGradient(r, g_h).norm() / distance;
        }
        maxSpeed = std::max(maxSpeed, (i.velocity + MaxDt * i.acceleration).norm());
        // std::cout << maxSpeed << "\n";
    }
    // use CFL heuristic to estimate the simulation time step, Equation 33
    const Scalar dt = maxSpeed > 0.0 ? std::min<Scalar>(MaxDt, 0.4 * g_spacing / maxSpeed) : MaxDt;
    for (Particle &i : particles)
        i.velocity += dt * i.acceleration;

    densityInfo = solvePressure(particles, dt, true); // Algorithm 5, constant density solver
    for (Particle &i : particles) {
        if (i.isBoundary) break; // Fluid particles precede the static boundary.
        if (wave && i.position.x() < wintiwelle::inletX + 1.5f * g_spacing)
            i.velocity = Vector3(wintiwelle::inletSpeed, 0, 0);
        i.position += dt * i.velocity;
    }
    if (wave) {
        auto endFluid = particles.end() - boundaryCount;
        particles.erase(std::remove_if(particles.begin(), endFluid, wintiwelle::outside), endFluid);
    }
    updateDensityAndFactor(particles, search);
    divergenceInfo = solvePressure(particles, dt, false); // Algorithm 4, divergence-free solver
    return dt;
}

std::vector<Particle> setupBox(NeighborSearch &search) {
    Mesh mesh;
    mesh.vertices.resize(8, Eigen::NoChange);
    mesh.vertices <<
        // clang-format off
        Eigen::RowVector3<Scalar>(0, 0, 0),
        Eigen::RowVector3<Scalar>(0, 0, BoxSize),
        Eigen::RowVector3<Scalar>(0, BoxSize, 0),
        Eigen::RowVector3<Scalar>(0, BoxSize, BoxSize),
        Eigen::RowVector3<Scalar>(BoxSize, 0, 0),
        Eigen::RowVector3<Scalar>(BoxSize, 0, BoxSize),
        Eigen::RowVector3<Scalar>(BoxSize, BoxSize, 0),
        Eigen::RowVector3<Scalar>(BoxSize, BoxSize, BoxSize);
    mesh.faces.resize(10, Eigen::NoChange);
    mesh.faces <<
        Eigen::RowVector3i(0, 1, 2),
        Eigen::RowVector3i(3, 2, 1),
        Eigen::RowVector3i(0, 4, 1),
        Eigen::RowVector3i(5, 1, 4),
        Eigen::RowVector3i(0, 2, 4),
        Eigen::RowVector3i(6, 4, 2),
        Eigen::RowVector3i(7, 5, 6),
        Eigen::RowVector3i(4, 6, 5),
        // Eigen::RowVector3i(7, 6, 3),
        // Eigen::RowVector3i(2, 3, 6),
        Eigen::RowVector3i(7, 3, 5),
        Eigen::RowVector3i(1, 5, 3);
    // clang-format on

    return sampleBoundary(mesh, g_spacing / 2, g_h, RestDensity, search);
}

int main(int argc, char **argv) {
    const bool writeOutput = argc > 1 && std::string(argv[argc - 1]) == "--write";
    if (writeOutput)
        --argc;

    const std::string scene = argc > 1 ? argv[1] : "cube";
    if (argc > 5 || (scene != "cube" && scene != "waterfall" && scene != "wave" && scene != "wintiwelle")) {
        std::cerr << "Usage: standing_wave [cube|waterfall|wintiwelle] [initial-particle-count] [output-dir] [frame-count] [--write]\n";
        return 1;
    }
    const bool waterfall = scene == "waterfall";
    const bool wave = scene == "wintiwelle" || scene == "wave";
    size_t particleCount = wave ? 512 : waterfall ? 128 : 2048;
    if (argc >= 3) {
        const std::string input = argv[2];
        const auto result = std::from_chars(input.data(), input.data() + input.size(), particleCount);
        if (result.ec != std::errc() || result.ptr != input.data() + input.size() || particleCount < 1) {
            std::cerr << "Particle count must be a positive whole number.\n";
            return 1;
        }
    }

    std::vector<Particle> particles;
    Mesh channel;
    int ny = 0, nz = 0;
    if (wave) {
        channel = wintiwelle::channelMesh();
        g_spacing = wintiwelle::seedPool(particles, particleCount, RestDensity);
    } else {
        // Keep the initial physical size: cube 0.8^3 m, waterfall 0.4 x 0.4 x 0.8 m.
        // Use enough lattice cells for the requested count; the last layer may be partial.
        int nx = 1;
        while (1LL * nx * nx * nx * (waterfall ? 2 : 1) < particleCount)
            ++nx;
        ny = nx;
        nz = waterfall ? 2 * nx : nx;
        g_spacing = (waterfall ? 0.4 : 0.8) / nx;
        const Scalar mass = RestDensity * g_spacing * g_spacing * g_spacing;
        const Vector3 origin = waterfall ? Vector3(g_spacing / 2.0, LedgeHeight + g_spacing / 2.0, 0.2 + g_spacing / 2.0)
                                         : Vector3::Constant(0.2 + g_spacing / 2.0);
        const Vector3 velocity = waterfall ? Vector3(InletSpeed, 0.0, 0.0) : Vector3::Zero();

        for (int x = 0; x < nx; ++x) {
            for (int y = 0; y < ny; ++y) {
                for (int z = 0; z < nz && particles.size() < particleCount; ++z) {
                    const Vector3 position = origin + g_spacing * Vector3(x, y, z);
                    particles.push_back({position, velocity, mass});
                }
            }
        }
    }
    g_h = 2.0f * g_spacing;
    const Scalar emissionInterval = g_spacing / (wave ? wintiwelle::inletSpeed : InletSpeed);
    NeighborSearch search;
    auto boundaryParticles = wave ? sampleBoundary(channel, g_spacing / 2, g_h, RestDensity, search) : setupBox(search);
    const size_t boundaryCount = boundaryParticles.size();
    particles.insert(particles.end(), std::make_move_iterator(boundaryParticles.begin()), std::make_move_iterator(boundaryParticles.end()));
    boundaryParticles.clear();

    std::cout << "Scene: " << scene << ", initial particles: " << particles.size() << ", spacing: " << g_spacing
              << " m\n";


    updateDensityAndFactor(particles, search);

    unsigned int nextId = 0;
    auto assignIds = [&](size_t first, size_t end) {
        for (size_t i = first; i < end; ++i)
            particles[i].id = nextId++;
    };
    assignIds(0, particles.size() - boundaryCount);
    Scalar time = 0;
    Scalar nextEmission = wave ? 0 : emissionInterval;
    SolverInfo densityInfo, divergenceInfo;
    auto advance = [&]() {
        if ((wave || waterfall) && time >= nextEmission) {
            const size_t oldSize = particles.size();
            const size_t oldFluidCount = oldSize - boundaryCount;
            if (wave) {
                wintiwelle::emitLayer(particles, oldFluidCount, g_spacing, RestDensity);
            } else {
                emitWaterfallLayer(particles, ny, nz);
                std::rotate(particles.begin() + oldFluidCount, particles.begin() + oldSize, particles.end());
            }
            assignIds(oldFluidCount, particles.size() - boundaryCount);
            updateDensityAndFactor(particles, search);
            nextEmission = time + emissionInterval;
        }
        time += step(particles, densityInfo, divergenceInfo, search, wave, boundaryCount);
    };

    if (writeOutput) {
        const std::filesystem::path outputFolder = argc >= 4 ? argv[3] : "output";
        std::filesystem::create_directories(outputFolder);

        size_t maxFrames = 250; // 5 simulated seconds
        if (argc == 5) {
            const std::string input = argv[4];
            const auto result = std::from_chars(input.data(), input.data() + input.size(), maxFrames);
            if (result.ec != std::errc() || result.ptr != input.data() + input.size() || maxFrames < 1) {
                std::cerr << "Frame count must be a positive whole number.\n";
                return 1;
            }
        }

        std::ofstream params(outputFolder / "params.txt");
        params.precision(17);
        params << g_spacing / 2.0 << ' ' << particles.front().mass << '\n';
        params.close();
        if (!params) {
            std::cerr << "Could not write params.txt\n";
            return 1;
        }

        if (wave) channel.writeObj(outputFolder / "wave_channel.obj");
        Scalar nextOutput = 0;
        size_t frame = 0;
        while (frame < maxFrames) {
            if (time >= nextOutput) {
                const auto fluid = std::span(particles).first(particles.size() - boundaryCount);
                writeFrame(outputFolder, frame++, time, fluid);
                std::cout << "Frame " << frame << "/" << maxFrames << std::endl;
                nextOutput += 1.0 / 50.0;
                continue;
            }
            advance();
        }
        return 0;
    }

    std::vector<Vector3> positions;
    std::vector<Scalar> densities;
    for (const Particle &p : particles) {
        if (wave && p.isBoundary) break;
        positions.push_back(p.position);
        densities.push_back(p.density);
    }

    polyscope::init();
    // Keep the view scale fixed when particles enter or leave the scene.
    polyscope::options::automaticallyComputeSceneExtents = false;
    const auto extent = wave ? glm::vec3(74, 4, 18) : glm::vec3(BoxSize);
    polyscope::state::boundingBox = {glm::vec3(0), extent};
    polyscope::state::lengthScale = glm::length(extent);
    polyscope::view::setUpDir(polyscope::UpDir::YUp);
    polyscope::options::groundPlaneHeightMode = polyscope::GroundPlaneHeightMode::Manual;
    polyscope::options::groundPlaneHeight = 0.0;

    if (wave) {
        polyscope::options::groundPlaneMode = polyscope::GroundPlaneMode::None;
        polyscope::registerSurfaceMesh("Wintiwelle channel", channel.vertices, channel.faces);
        polyscope::view::lookAt({41, 46, 57}, {37, 1, 9});
    }
    if (waterfall) {
        // Draw the same platform used by the collision rule above.
        const std::vector<Vector3> vertices = {
            {     0.0, LedgeHeight,     0.0},
            {     0.0, LedgeHeight, BoxSize},
            {LedgeEnd, LedgeHeight, BoxSize},
            {LedgeEnd, LedgeHeight,     0.0}
        };
        const std::vector<std::vector<int>> faces = {
            {0, 1, 2, 3}
        };
        polyscope::registerSurfaceMesh("waterfall ledge", vertices, faces);
    }

    auto *cloud = polyscope::registerPointCloud("particles", positions);
    cloud->setPointRadius((wave ? 0.45f : 0.2f) * g_spacing, false);
    auto *density = cloud->addScalarQuantity("density (kg/m^3)", densities);
    density->setMapRange({0.0, 1.2 * RestDensity});
    density->setColorMap("viridis");
    density->setEnabled(true);

    bool running = false;
    polyscope::state::userCallback = [&]() {
        ImGui::Text("Scene: %s", scene.c_str());
        ImGui::Checkbox("Run", &running);
        const bool singleStep = ImGui::Button("Step");
        ImGui::Text("Simulation time: %.3f s", time);
        ImGui::Text("Fluid: %zu   Boundary: %zu", particles.size() - boundaryCount, boundaryCount);
        ImGui::Text("Density: %d iterations, %.4f%% error", densityInfo.iterations, 100.0 * densityInfo.error);
        ImGui::Text("Divergence: %d iterations, %.5f /s error", divergenceInfo.iterations, divergenceInfo.error);
        if (densityInfo.error > DensityTolerance || divergenceInfo.error > DivergenceTolerance)
            ImGui::TextUnformatted("Iteration limit reached; residual exceeds tolerance.");
        if (!running && !singleStep)
            return;

        const int steps = singleStep ? 1 : 5;
        for (int s = 0; s < steps; ++s)
            advance();

        // Algorithm 6 already reconstructed densities at the displayed positions.
        const size_t visible = wave ? particles.size() - boundaryCount : particles.size();
        const bool countChanged = positions.size() != visible;
        positions.resize(visible);
        densities.resize(visible);
        for (size_t i = 0; i < visible; ++i) {
            positions[i] = particles[i].position;
            densities[i] = particles[i].density;
        }
        if (countChanged) {
            // Polyscope needs a new point cloud when the number of points changes.
            cloud = polyscope::registerPointCloud("particles", positions);
            cloud->setPointRadius((wave ? 0.45f : 0.2f) * g_spacing, false);
            density = cloud->addScalarQuantity("density (kg/m^3)", densities);
            density->setMapRange({0.0, 1.2 * RestDensity});
            density->setColorMap("viridis");
            density->setEnabled(true);
        } else {
            cloud->updatePointPositions(positions);
            density->updateData(densities);
        }
    };
    polyscope::show();
}