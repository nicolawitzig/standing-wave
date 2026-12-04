#include "wave_channel.h"
#include "src/pressure/gpu.h"
#include <Eigen/Core>
#include <omp.h>
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>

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

enum class Scene { cube, waterfall, wave };
Vec3 domainSize = Vec3::Constant(boxSize);

// Amortize OpenMP scheduling and barriers on small particle sets.
int workerCount(size_t particleCount) {
    constexpr size_t particlesPerWorker = 128;
    const size_t workers = std::max(size_t{1}, particleCount / particlesPerWorker);
    return static_cast<int>(std::min<size_t>(workers, omp_get_max_threads()));
}

// Compact hashing (Ihmsen et al., section 4.5): grid keys index a compact list of occupied cells.
class NeighborSearch {
    struct Cell {
        Eigen::Vector3i coordinates;
        std::vector<size_t> particles;
    };
    std::unordered_map<size_t, size_t> slotByKey;
    std::vector<Cell> cells;

public:
    void findNeighbors(std::vector<Particle>& particles);
};

void NeighborSearch::findNeighbors(std::vector<Particle>& particles) {
    const Eigen::Vector3i n = (domainSize / h).array().ceil().cast<int>();
    auto cellOf = [&n](const Vec3& position) -> Eigen::Vector3i {
        return (position / h).array().floor().cast<int>().max(0).min(n.array() - 1);
    };
    auto cellIndex = [&n](int x, int y, int z) {
        return (static_cast<size_t>(x) * n.y() + y) * n.z() + z;
    };

    // Reuse cell storage across steps. Only slots assigned during this rebuild are active.
    slotByKey.clear();
    for (size_t j = 0; j < particles.size(); ++j) {
        const auto coord = cellOf(particles[j].position);
        const size_t key = cellIndex(coord.x(), coord.y(), coord.z());
        const auto [entry, inserted] = slotByKey.try_emplace(key, slotByKey.size());
        const size_t slot = entry->second;
        if (inserted) {
            if (slot == cells.size()) cells.emplace_back();
            cells[slot].coordinates = coord;
            cells[slot].particles.clear();
        }
        cells[slot].particles.push_back(j);
    }

    // The grid is read-only here. Each occupied cell owns its particles' neighbor lists.
    const int workers = workerCount(particles.size());
    #pragma omp parallel for schedule(static) num_threads(workers) if(workers > 1)
    for (std::ptrdiff_t slot = 0; slot < static_cast<std::ptrdiff_t>(slotByKey.size()); ++slot) {
        const Cell& cell = cells[slot];
        const auto& coord = cell.coordinates;
        // All particles in this cell share the same 3 x 3 x 3 stencil.
        std::array<size_t, 27> candidateSlots;
        size_t count = 0;
        const Eigen::Vector3i first = (coord.array() - 1).max(0);
        const Eigen::Vector3i last = (coord.array() + 1).min(n.array() - 1);
        for (int x = first.x(); x <= last.x(); ++x) {
            for (int y = first.y(); y <= last.y(); ++y) {
                for (int z = first.z(); z <= last.z(); ++z) {
                    const auto entry = slotByKey.find(cellIndex(x, y, z));
                    if (entry != slotByKey.end()) candidateSlots[count++] = entry->second;
                }
            }
        }

        for (size_t index : cell.particles) {
            Particle& i = particles[index];
            i.neighbors.clear();
            for (size_t k = 0; k < count; ++k) {
                for (size_t j : cells[candidateSlots[k]].particles) {
                    // Strict spherical support, including the particle itself.
                    if ((i.position - particles[j].position).squaredNorm() < h * h)
                        i.neighbors.push_back(j);
                }
            }
        }
    }
}

// An inlet emits one cross-section each time the flow advances by one spacing.
struct Inlet {
    Vec3 origin;
    double speed;
    int rows, columns;
};

void emitLayer(std::vector<Particle>& particles, const Inlet& inlet, unsigned int& nextId) {
    const double mass = restDensity * spacing * spacing * spacing;
    for (int y = 0; y < inlet.rows; ++y) {
        for (int z = 0; z < inlet.columns; ++z) {
            const Vec3 position = inlet.origin + spacing * Vec3(0, y, z);
            const bool occupied = std::any_of(particles.begin(), particles.end(), [&](const Particle& p) {
                return (p.position - position).squaredNorm() < 0.64 * spacing * spacing;
            });
            if (!occupied) particles.push_back({position, Vec3(inlet.speed, 0.0, 0.0), mass, nextId++});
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
void updateDensityAndFactor(std::vector<Particle>& particles, NeighborSearch& search) {
    gpuPressure().invalidateGeometry();
    search.findNeighbors(particles);
    const int workers = workerCount(particles.size());
    #pragma omp parallel for schedule(static) num_threads(workers) if(workers > 1)
    for (std::ptrdiff_t particleIndex = 0; particleIndex < static_cast<std::ptrdiff_t>(particles.size()); ++particleIndex) {
        Particle& i = particles[particleIndex];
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

// Algorithms 5 and 4 share the correction loop, only their source term differs,
// correctDensity bool switches between the algorithms , true => predicted density error, false => density time derivative.
SolverInfo solvePressureCPU(std::vector<Particle>& particles, double dt, bool correctDensity) {
    SolverInfo info;
    if (particles.empty()) return info;
    const int minIterations = correctDensity ? 2 : 1;
    const double tolerance = correctDensity ? densityTolerance : divergenceTolerance;
    const int workers = workerCount(particles.size());
    std::vector<double> normalizedErrors(particles.size());
    while (true) {
        // Compute ALL pressures before changing ANY velocity.
        #pragma omp parallel for schedule(static) num_threads(workers) if(workers > 1)
        for (std::ptrdiff_t index = 0; index < static_cast<std::ptrdiff_t>(particles.size()); ++index) {
            Particle& i = particles[index];
            const double rate = densityRate(i, particles);
            const double residual = correctDensity
                ? i.density + dt * rate - restDensity // Equation 82
                : rate;                              // Equation 80
            // Free-surface choice: correct compression only, avoiding attraction.
            const double error = std::max(residual, 0.0);
            normalizedErrors[index] = error / restDensity;
            const double scale = correctDensity ? dt * dt : dt;
            i.pressure = error * i.factor / scale; // Equation 81 or 79
        }
        // Preserve the serial summation order for the convergence decision.
        info.error = 0.0;
        for (double error : normalizedErrors) info.error += error;
        info.error /= particles.size();
        if (info.iterations >= minIterations && info.error <= tolerance) break;
        if (info.iterations >= maxIterations) break; // report residual even if unsolved

        // Symmetric pressure gradient. Pressures and positions are fixed here,
        // so each velocity can be updated without affecting another correction.
        #pragma omp parallel for schedule(static) num_threads(workers) if(workers > 1)
        for (std::ptrdiff_t particleIndex = 0; particleIndex < static_cast<std::ptrdiff_t>(particles.size()); ++particleIndex) {
            Particle& i = particles[particleIndex];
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

// Both DFSPH solves (Algorithms 4 and 5) use the same backend.
SolverInfo solvePressure(std::vector<Particle>& particles, double dt, bool correctDensity) {
    SolverInfo info;
    if (particles.empty()) return info;
    if (gpuPressure().solve(particles, h, dt, restDensity, correctDensity,
                            correctDensity ? densityTolerance : divergenceTolerance, maxIterations, info))
        return info;
    return solvePressureCPU(particles, dt, correctDensity);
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
            Scene scene, double remaining, NeighborSearch& search) {
    const int workers = workerCount(particles.size());
    #pragma omp parallel for schedule(static) num_threads(workers) if(workers > 1)
    for (std::ptrdiff_t particleIndex = 0; particleIndex < static_cast<std::ptrdiff_t>(particles.size()); ++particleIndex) {
        Particle& i = particles[particleIndex];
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
    }
    double maxSpeed = 0.0;
    for (const Particle& i : particles)
        maxSpeed = std::max(maxSpeed, (i.velocity + maxDt * i.acceleration).norm());
    // use CFL heuristic to estimate the sumulation time step, Equation 33
    const double cflDt = maxSpeed > 0.0 ? std::min(maxDt, 0.4 * spacing / maxSpeed) : maxDt;
    // Split the last two steps evenly to avoid a tiny residual time step.
    const double dt = remaining <= cflDt ? remaining : std::min(cflDt, remaining / 2.0);
    for (Particle& i : particles) i.velocity += dt * i.acceleration;

    densityInfo = solvePressure(particles, dt, true); // Algorithm 5, constant density solver
    #pragma omp parallel for schedule(static) num_threads(workers) if(workers > 1)
    for (std::ptrdiff_t index = 0; index < static_cast<std::ptrdiff_t>(particles.size()); ++index) {
        Particle& i = particles[index];
        // Prescribe the feed velocity across the first wave inlet layer.
        if (scene == Scene::wave && i.position.x() < 1.5 * spacing)
            i.velocity = Vec3(wave::inletSpeed, 0.0, 0.0);
        const double oldHeight = i.position.y();
        i.position += dt * i.velocity;

        if (scene == Scene::wave) {
            wave::collide(i.position, i.velocity, spacing / 2.0);
            continue;
        }
        collideWithBox(i);
        // One-sided platform: catch particles crossing its top from above.
        // Past the edge they fall freely; particles underneath are not lifted.
        const double contactHeight = ledgeHeight + spacing / 2.0;
        if (scene == Scene::waterfall && i.position.x() <= ledgeEnd
            && oldHeight >= contactHeight && i.position.y() < contactHeight) {
            i.position.y() = contactHeight;
            i.velocity.y() = std::max(i.velocity.y(), 0.0);
        }
    }
    if (scene != Scene::cube) {
        particles.erase(std::remove_if(particles.begin(), particles.end(), [scene](const Particle& p) {
            if (scene == Scene::wave) return p.position.x() >= wave::outlet;
            return p.position.y() <= spacing / 2.0;
        }), particles.end());
    }
    updateDensityAndFactor(particles, search);
    divergenceInfo = solvePressure(particles, dt, false); // Algorithm 4, divergence-free solver
    return dt;
}

// Legacy binary VTK stores every numeric value in big-endian byte order.
template<typename T>
void writeBigEndian(std::ostream& out, T value) {
    const unsigned int one = 1;
    char* bytes = reinterpret_cast<char*>(&value);
    if (*reinterpret_cast<const char*>(&one) == 1)
        std::reverse(bytes, bytes + sizeof(value));
    out.write(bytes, sizeof(value));
}

void writeFrame(const std::filesystem::path& folder, size_t frame, double time,
                const std::vector<Particle>& particles) {
    const auto path = folder / ("ParticleData_Fluid_" + std::to_string(frame) + ".vtk");
    std::ofstream out;
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.open(path, std::ios::binary);
    const size_t n = particles.size();
    out << "# vtk DataFile Version 4.1\nDFSPH at " << std::setprecision(17) << time
        << " s\nBINARY\nDATASET UNSTRUCTURED_GRID\nPOINTS " << n << " double\n";
    for (const Particle& p : particles)
        for (int axis = 0; axis < 3; ++axis) writeBigEndian(out, p.position[axis]);

    out << "\nCELLS " << n << " " << 2 * n << "\n";
    for (size_t i = 0; i < n; ++i) {
        writeBigEndian(out, 1u);
        writeBigEndian(out, static_cast<unsigned int>(i));
    }
    out << "\nCELL_TYPES " << n << "\n";
    for (size_t i = 0; i < n; ++i) writeBigEndian(out, 1u);

    out << "\nPOINT_DATA " << n << "\nSCALARS id unsigned_int 1\nLOOKUP_TABLE default\n";
    for (const Particle& p : particles) writeBigEndian(out, p.id);
    out << "\nFIELD FieldData 2\ndensity 1 " << n << " double\n";
    for (const Particle& p : particles) writeBigEndian(out, p.density);
    out << "\nvelocity 3 " << n << " double\n";
    for (const Particle& p : particles)
        for (int axis = 0; axis < 3; ++axis) writeBigEndian(out, p.velocity[axis]);
    out << '\n';
    out.close();
}

int main(int argc, char** argv) try {
    const std::string name = argc > 3 ? argv[3] : "cube";
    if (argc < 3 || argc > 5 || (name != "cube" && name != "waterfall" && name != "wave")) {
        std::cerr << "Usage: sph <seconds> <output-folder> [cube|waterfall|wave] [initial-particle-count]\n";
        return 1;
    }
    char* end;
    const double duration = std::strtod(argv[1], &end);
    if (*end != '\0' || !std::isfinite(duration) || duration <= 0.0) {
        std::cerr << "Simulation time must be a positive finite number of seconds.\n";
        return 1;
    }
    const Scene scene = name == "wave" ? Scene::wave : name == "waterfall" ? Scene::waterfall : Scene::cube;
    int particleCount = scene == Scene::wave ? 2880 : scene == Scene::waterfall ? 128 : 512;
    if (argc == 5) {
        const std::string input = argv[4];
        const auto result = std::from_chars(input.data(), input.data() + input.size(), particleCount);
        if (result.ec != std::errc() || result.ptr != input.data() + input.size() || particleCount < 1) {
            std::cerr << "Particle count must be a positive whole number.\n";
            return 1;
        }
    }

    gpuPressure(); // Select the device before writing any output.
    const std::filesystem::path folder = argv[2];
    std::filesystem::create_directories(folder);
    if (!std::filesystem::is_empty(folder)) {
        std::cerr << "Choose an empty output folder: " << folder << '\n';
        return 1;
    }

    // Seed a rectangular block on a cell-centred lattice.
    int rows, columns;
    Vec3 origin, pitch, velocity;
    Inlet inlet;
    if (scene == Scene::wave) {
        const double volume = wave::poolLength * wave::initialPoolDepth * wave::width;
        spacing = std::min({wave::inletDepth, wave::initialPoolDepth, std::cbrt(volume / particleCount)});
        // Fit whole particle diameters between the bed and the initial waterline.
        rows = std::max(1, static_cast<int>(std::floor(wave::initialPoolDepth / spacing)));
        columns = std::max(1, static_cast<int>(std::round(wave::width / spacing)));
        const int slices = 1 + (particleCount - 1) / (rows * columns);
        pitch = Vec3(wave::poolLength / slices, wave::initialPoolDepth / rows, wave::width / columns);
        origin = Vec3(wave::poolStart, 0.0, 0.0) + 0.5 * pitch;
        velocity = Vec3::Zero();
        const int inletRows = std::max(1, static_cast<int>(std::round(wave::inletDepth / spacing)));
        const int inletColumns = std::max(1, static_cast<int>(std::floor(wave::width / spacing + 1e-9)));
        const double firstZ = (wave::width - (inletColumns - 1) * spacing) / 2.0;
        inlet = {Vec3(spacing / 2.0, wave::inletBed + spacing / 2.0, firstZ),
                 wave::inletSpeed, inletRows, inletColumns};
        domainSize = Vec3(wave::outlet, wave::inletBed + 2.0 * wave::inletDepth, wave::width);
    } else {
        const bool waterfall = scene == Scene::waterfall;
        rows = 1;
        while (1LL * rows * rows * rows * (waterfall ? 2 : 1) < particleCount) ++rows;
        columns = waterfall ? 2 * rows : rows;
        spacing = (waterfall ? 0.4 : 0.8) / rows;
        pitch = Vec3::Constant(spacing);
        origin = (waterfall ? Vec3(0.0, ledgeHeight, 0.2) : Vec3::Constant(0.2)) + 0.5 * pitch;
        velocity = waterfall ? Vec3(inletSpeed, 0.0, 0.0) : Vec3::Zero();
        inlet = {origin, inletSpeed, rows, columns};
    }
    h = 2.0 * spacing;
    const double emissionInterval = spacing / inlet.speed;
    const double mass = restDensity * spacing * spacing * spacing;
    unsigned int nextId = 0;
    std::vector<Particle> particles;
    for (int i = 0; i < particleCount; ++i) {
        const Vec3 cell(i / (rows * columns), (i / columns) % rows, i % columns);
        particles.push_back({origin + cell.cwiseProduct(pitch), velocity, mass, nextId++});
    }

    std::cout << "Scene: " << name << ", initial particles: " << particles.size()
              << ", spacing: " << spacing << " m\n";
    if (scene == Scene::wave) wave::writeMesh(folder);
    NeighborSearch search;
    updateDensityAndFactor(particles, search);
    double time = 0.0;
    double nextEmission = scene == Scene::wave ? 0.0 : emissionInterval;
    size_t frame = 0;
    writeFrame(folder, frame, time, particles);
    std::ofstream params(folder / "params.txt");
    params.precision(17);
    params << spacing / 2.0 << ' ' << mass << '\n';
    if (!params) throw std::runtime_error("Could not write params.txt");
    while (time < duration) {
        const double target = std::min(++frame / 50.0, duration);
        while (time < target) {
            if (scene != Scene::cube && time >= nextEmission) {
                emitLayer(particles, inlet, nextId);
                updateDensityAndFactor(particles, search);
                nextEmission = time + emissionInterval;
            }
            SolverInfo densityInfo, divergenceInfo;
            time += step(particles, densityInfo, divergenceInfo, scene, target - time, search);
        }
        writeFrame(folder, frame, time, particles);
    }
    std::cout << "Wrote " << frame + 1 << " frames to " << folder << '\n';
} catch (const std::exception& error) {
    std::cerr << "Simulation failed: " << error.what() << '\n';
    return 1;
}
