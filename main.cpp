#include <Eigen/Core>
#include <imgui.h>
#include <polyscope/point_cloud.h>
#include <polyscope/surface_mesh.h>
#include <polyscope/polyscope.h>
#include <polyscope/view.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

using Vec3 = Eigen::Vector3d;
constexpr double pi = 3.141592653589793;
double spacing = 0.1;                  // metres; configured once from the initial particle count
constexpr double restDensity = 1000.0;  // kg / m^3
double h = 2.0 * spacing;              // kernel support radius, metres
constexpr double viscosity = 0.01;      // kinematic viscosity, m^2 / s
constexpr double maxDt = 0.001;         // upper limit for the CFL time step
constexpr double densityTolerance = 0.001; // average excess density / restDensity
constexpr double divergenceTolerance = 0.001; // average positive density rate / restDensity, 1/s
constexpr int maxIterations = 100;
constexpr double boxSize = 1.2;         // metres, same extent along each axis
constexpr double ledgeHeight = 0.65;    // waterfall platform, metres
constexpr double ledgeEnd = 0.45;       // water flows toward +x, then falls here
constexpr double inletSpeed = 0.7;     // metres per second

struct Particle {
    Vec3 position;
    Vec3 velocity;
    double mass;
    double density = 0.0;
    double pressure = 0.0;
    double factor = 0.0;                // k_i in Equation 79
    Vec3 acceleration = Vec3::Zero();
    std::vector<size_t> neighbors;      // indices into particles, including this particle
};

// Neighborhood Search, cells of width h, search the current cell and all neighbours (also diagonal so total 26).
void findNeighbors(std::vector<Particle>& particles) {
    const int n = static_cast<int>(std::ceil(boxSize / h)); // cells along each axis
    std::vector<std::vector<size_t>> cells(n * n * n);
    auto coordinate = [n](double position) {
        return std::clamp(static_cast<int>(std::floor(position / h)), 0, n - 1);
    };
    auto cellIndex = [n](int x, int y, int z) { return (x * n + y) * n + z; };

    // Put every particle index into one grid cell.
    for (size_t j = 0; j < particles.size(); ++j) {
        const Vec3& p = particles[j].position;
        cells[cellIndex(coordinate(p.x()), coordinate(p.y()), coordinate(p.z()))].push_back(j);
    }

    for (Particle& i : particles) {
        i.neighbors.clear();
        const int cx = coordinate(i.position.x());
        const int cy = coordinate(i.position.y());
        const int cz = coordinate(i.position.z());
        for (int x = cx - 1; x <= cx + 1; ++x) {
            for (int y = cy - 1; y <= cy + 1; ++y) {
                for (int z = cz - 1; z <= cz + 1; ++z) {
                    if (x < 0 || y < 0 || z < 0 || x >= n || y >= n || z >= n) continue;
                    for (size_t j : cells[cellIndex(x, y, z)]) {
                        // Nearby cells are only candidates; enforce the spherical support.
                        if ((i.position - particles[j].position).squaredNorm() < h * h)
                            i.neighbors.push_back(j);
                    }
                }
            }
        }
    }
}

// inlet layer for waterfall example
void emitWaterfallLayer(std::vector<Particle>& particles, int rows, int columns) {
    const double mass = restDensity * spacing * spacing * spacing;
    for (int y = 0; y < rows; ++y) {
        for (int z = 0; z < columns; ++z) {
            const Vec3 position(spacing / 2.0, ledgeHeight + spacing / 2.0 + y * spacing,
                                0.2 + spacing / 2.0 + z * spacing);
            bool occupied = false;
            for (const Particle& p : particles) {
                if ((p.position - position).norm() < 0.8 * spacing) occupied = true;
            }
            if (!occupied) particles.push_back({position, Vec3(inletSpeed, 0.0, 0.0), mass});
        }
    }
}

// cubic-spline kernel, equation 4 in the paper
double kernel(const Vec3& r, double h) {
    const double q = r.norm() / h;

    // normalization factor for 3 dimensions
    const double sigma = 8.0 / (pi * h * h * h);

    if (q <= 0.5) return sigma * (1.0 + 6.0 * (q * q * q - q * q));
    if (q < 1.0) return sigma * 2.0 * std::pow(1.0 - q, 3);
    return 0.0;
}

// Gradient with respect to r = x_i - x_j, this is the same as with respect to x_i
Vec3 kernelGradient(const Vec3& r, double h) {
    const double distance = r.norm();
    const double q = distance / h;
    if (distance == 0.0 || q >= 1.0) return Vec3::Zero();

    // normalization factor for 3 dimensions
    const double sigma = 8.0 / (pi * h * h * h);
    const double derivative = (q <= 0.5)
        ? 18.0 * q * q - 12.0 * q
        : -6.0 * (1.0 - q) * (1.0 - q);
    return (sigma * derivative / h) * (r / distance);
}

// Rebuild after motion, emission, or removal; reuse neighbours during pressure solves.
void updateDensityAndFactor(std::vector<Particle>& particles) {
    findNeighbors(particles);
    for (Particle& i : particles) {
        i.density = 0.0;
        Vec3 gradientSum = Vec3::Zero();
        double squaredGradientSum = 0.0;
        for (size_t index : i.neighbors) {
            const Particle& j = particles[index];
            const Vec3 r = i.position - j.position;
            i.density += j.mass * kernel(r, h); // includes self contribution
            const Vec3 gradient = j.mass * kernelGradient(r, h);
            gradientSum += gradient;
            squaredGradientSum += gradient.squaredNorm();
        }
        const double denominator = gradientSum.squaredNorm() + squaredGradientSum;
        // Isolated particles cannot support a pressure correction.
        i.factor = denominator > 1e-12 ? i.density * i.density / denominator : 0.0;
    }
}

// positive means neighbours are moving together (compression), Equation 80.
double densityRate(const Particle& i, const std::vector<Particle>& particles) {
    double rate = 0.0;
    for (size_t index : i.neighbors) {
        const Particle& j = particles[index];
        rate += j.mass * (i.velocity - j.velocity).dot(
            kernelGradient(i.position - j.position, h));
    }
    return rate;
}

struct SolverInfo {
    int iterations = 0;
    double error = 0.0; // mean positive residual divided by restDensity
};

// Algorithms 5 and 4 share the correction loop, only their source term differs, 
// correctDensity bool switches between the algorithms , true => predicted density error, false => density time derivative.
SolverInfo solvePressure(std::vector<Particle>& particles, double dt, bool correctDensity) {
    SolverInfo info;
    if (particles.empty()) return info;
    const int minIterations = correctDensity ? 2 : 1;
    const double tolerance = correctDensity ? densityTolerance : divergenceTolerance;
    while (true) {
        info.error = 0.0;
        // Compute ALL pressures before changing ANY velocity.
        for (Particle& i : particles) {
            const double rate = densityRate(i, particles);
            const double residual = correctDensity
                ? i.density + dt * rate - restDensity // Equation 82
                : rate;                              // Equation 80
            // Free-surface choice: correct compression only, avoiding attraction.
            const double error = std::max(residual, 0.0);
            info.error += error / restDensity;
            const double scale = correctDensity ? dt * dt : dt;
            i.pressure = error * i.factor / scale; // Equation 81 or 79
        }
        info.error /= particles.size();
        if (info.iterations >= minIterations && info.error <= tolerance) break;
        if (info.iterations >= maxIterations) break; // report residual even if unsolved

        // Symmetric pressure gradient. Pressures and positions are fixed here,
        // so each velocity can be updated without affecting another correction.
        for (Particle& i : particles) {
            Vec3 acceleration = Vec3::Zero();
            for (size_t index : i.neighbors) {
                const Particle& j = particles[index];
                acceleration -= j.mass
                    * (i.pressure / (i.density * i.density)
                       + j.pressure / (j.density * j.density))
                    * kernelGradient(i.position - j.position, h);
            }
            i.velocity += dt * acceleration;
        }
        ++info.iterations;
    }
    return info;
}

// Simple collision approximation, reset velocities pushing particles out through the border
void collideWithBox(Particle& i) {
    for (int axis = 0; axis < 3; ++axis) {
        if (i.position[axis] < spacing / 2.0) {
            i.position[axis] = spacing / 2.0;
            i.velocity[axis] = std::max(i.velocity[axis], 0.0);
        }
        if (i.position[axis] > boxSize - spacing / 2.0) {
            i.position[axis] = boxSize - spacing / 2.0;
            i.velocity[axis] = std::min(i.velocity[axis], 0.0);
        }
    }
}

// Algorithm 6. Returns the time advanced by this step.
double step(std::vector<Particle>& particles, SolverInfo& densityInfo, SolverInfo& divergenceInfo,
            bool waterfall) {
    double maxSpeed = 0.0;
    for (Particle& i : particles) {
        i.acceleration = Vec3(0.0, -9.81, 0.0);
        for (size_t index : i.neighbors) {
            const Particle& j = particles[index];
            const Vec3 r = i.position - j.position;
            const double distance = r.norm();
            if (distance == 0.0 || distance >= h) continue;
            // Viscosity coefficient times the velocity Laplacian (Equation 23).
            i.acceleration -= 2.0 * viscosity * (j.mass / j.density)
                * (i.velocity - j.velocity) * kernelGradient(r, h).norm() / distance;
        }
        maxSpeed = std::max(maxSpeed, (i.velocity + maxDt * i.acceleration).norm());
    }
    // use CFL heuristic to estimate the sumulation time step, Equation 33
    const double dt = maxSpeed > 0.0 ? std::min(maxDt, 0.4 * spacing / maxSpeed) : maxDt;
    for (Particle& i : particles) i.velocity += dt * i.acceleration;

    densityInfo = solvePressure(particles, dt, true); // Algorithm 5, constant density solver
    for (Particle& i : particles) {
        const double oldHeight = i.position.y();
        i.position += dt * i.velocity;

        // simple boundry model, implementing box and waterfall example
        collideWithBox(i);
        // One-sided platform: catch particles crossing its top from above.
        // Past the edge they fall freely; particles underneath are not lifted.
        const double contactHeight = ledgeHeight + spacing / 2.0;
        if (waterfall && i.position.x() <= ledgeEnd
            && oldHeight >= contactHeight && i.position.y() < contactHeight) {
            i.position.y() = contactHeight;
            i.velocity.y() = std::max(i.velocity.y(), 0.0);
        }
    }
    if (waterfall) {
        // remove particles that have reached the floor.
        particles.erase(std::remove_if(particles.begin(), particles.end(), [](const Particle& p) {
            return p.position.y() <= spacing / 2.0;
        }), particles.end());
    }
    updateDensityAndFactor(particles);
    divergenceInfo = solvePressure(particles, dt, false); // Algorithm 4, divergence-free solver
    return dt;
}

int main(int argc, char** argv) {
    const std::string scene = argc > 1 ? argv[1] : "cube";
    if (argc > 3 || (scene != "cube" && scene != "waterfall")) {
        std::cerr << "Usage: ./build/sph [cube|waterfall] [initial-particle-count]\n";
        return 1;
    }
    const bool waterfall = scene == "waterfall";
    int particleCount = waterfall ? 128 : 512;
    if (argc == 3) {
        const std::string input = argv[2];
        const auto result = std::from_chars(input.data(), input.data() + input.size(), particleCount);
        if (result.ec != std::errc() || result.ptr != input.data() + input.size() || particleCount < 1) {
            std::cerr << "Particle count must be a positive whole number.\n";
            return 1;
        }
    }

    // Keep the initial physical size: cube 0.8^3 m, waterfall 0.4 x 0.4 x 0.8 m.
    // Use enough lattice cells for the requested count; the last layer may be partial.
    int nx = 1;
    while (1LL * nx * nx * nx * (waterfall ? 2 : 1) < particleCount) ++nx;
    const int ny = nx;
    const int nz = waterfall ? 2 * nx : nx;
    spacing = (waterfall ? 0.4 : 0.8) / nx;
    h = 2.0 * spacing;
    const double emissionInterval = spacing / inletSpeed;
    const double mass = restDensity * spacing * spacing * spacing;
    const Vec3 origin = waterfall ? Vec3(spacing / 2.0, ledgeHeight + spacing / 2.0, 0.2 + spacing / 2.0)
                                  : Vec3::Constant(0.2 + spacing / 2.0);
    const Vec3 velocity = waterfall ? Vec3(inletSpeed, 0.0, 0.0) : Vec3::Zero();

    std::vector<Particle> particles;
    for (int x = 0; x < nx; ++x) {
        for (int y = 0; y < ny; ++y) {
            for (int z = 0; z < nz && particles.size() < static_cast<size_t>(particleCount); ++z) {
                const Vec3 position = origin + spacing * Vec3(x, y, z);
                particles.push_back({position, velocity, mass});
            }
        }
    }

    std::cout << "Scene: " << scene << ", initial particles: " << particles.size()
              << ", spacing: " << spacing << " m\n";
    updateDensityAndFactor(particles);
    std::vector<Vec3> positions;
    std::vector<double> densities;
    for (const Particle& p : particles) {
        positions.push_back(p.position);
        densities.push_back(p.density);
    }

    polyscope::init();
    // Keep the view scale fixed when particles enter or leave the scene.
    polyscope::options::automaticallyComputeSceneExtents = false;
    polyscope::state::boundingBox = {glm::vec3(0.0f), glm::vec3(boxSize)};
    polyscope::state::lengthScale = std::sqrt(3.0) * boxSize;
    polyscope::view::setUpDir(polyscope::UpDir::YUp);
    polyscope::options::groundPlaneHeightMode = polyscope::GroundPlaneHeightMode::Manual;
    polyscope::options::groundPlaneHeight = 0.0;

    if (waterfall) {
        // Draw the same platform used by the collision rule above.
        const std::vector<Vec3> vertices = {
            {0.0, ledgeHeight, 0.0}, {0.0, ledgeHeight, boxSize},
            {ledgeEnd, ledgeHeight, boxSize}, {ledgeEnd, ledgeHeight, 0.0}};
        const std::vector<std::vector<int>> faces = {{0, 1, 2, 3}};
        polyscope::registerSurfaceMesh("waterfall ledge", vertices, faces);
    }

    auto* cloud = polyscope::registerPointCloud("particles", positions);
    cloud->setPointRadius(0.2 * spacing, false);
    auto* density = cloud->addScalarQuantity("density (kg/m^3)", densities);
    density->setMapRange({0.0, 1.2 * restDensity});
    density->setColorMap("viridis");
    density->setEnabled(true);

    bool running = false;
    double time = 0.0;
    double nextEmission = emissionInterval;
    SolverInfo densityInfo, divergenceInfo;
    polyscope::state::userCallback = [&]() {
        ImGui::Text("Scene: %s", scene.c_str());
        ImGui::Checkbox("Run", &running);
        const bool singleStep = ImGui::Button("Step");
        ImGui::Text("Simulation time: %.3f s", time);
        ImGui::Text("Particles: %zu", particles.size());
        ImGui::Text("Density: %d iterations, %.4f%% error", densityInfo.iterations, 100.0 * densityInfo.error);
        ImGui::Text("Divergence: %d iterations, %.5f /s error", divergenceInfo.iterations, divergenceInfo.error);
        if (densityInfo.error > densityTolerance || divergenceInfo.error > divergenceTolerance)
            ImGui::TextUnformatted("Iteration limit reached; residual exceeds tolerance.");
        if (!running && !singleStep) return;

        const int steps = singleStep ? 1 : 5;
        for (int s = 0; s < steps; ++s) {
            if (waterfall && time >= nextEmission) {
                emitWaterfallLayer(particles, ny, nz);
                updateDensityAndFactor(particles); // new neighbours change both quantities
                nextEmission = time + emissionInterval;
            }
            time += step(particles, densityInfo, divergenceInfo, waterfall);
        }

        // Algorithm 6 already reconstructed densities at the displayed positions.
        const bool countChanged = positions.size() != particles.size();
        positions.resize(particles.size());
        densities.resize(particles.size());
        for (size_t i = 0; i < particles.size(); ++i) {
            positions[i] = particles[i].position;
            densities[i] = particles[i].density;
        }
        if (countChanged) {
            // Polyscope needs a new point cloud when the number of points changes.
            cloud = polyscope::registerPointCloud("particles", positions);
            cloud->setPointRadius(0.2 * spacing, false);
            density = cloud->addScalarQuantity("density (kg/m^3)", densities);
            density->setMapRange({0.0, 1.2 * restDensity});
            density->setColorMap("viridis");
            density->setEnabled(true);
        } else {
            cloud->updatePointPositions(positions);
            density->updateData(densities);
        }
    };
    polyscope::show();
}
