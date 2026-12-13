#include "simulation.h"

#include <algorithm>

#include "gpu_pressure/gpu.h"

unsigned int Particle::s_nextParticleId = 0;

void NeighborSearch::removeFromCell(const size_t index) {
    auto old = m_slotByKey.find(m_particleCells[index]);
    const size_t slot = old->second;
    auto &members = m_cells[slot].indices;
    members.erase(std::lower_bound(members.begin(), members.end(), index));
    if (!members.empty()) return;

    m_slotByKey.erase(old);
    if (slot != m_cells.size() - 1) {
        m_cells[slot] = std::move(m_cells.back());
        m_slotByKey.at(m_cells[slot].coordinates) = slot;
    }
    m_cells.pop_back();
}

void NeighborSearch::setBoundary(std::span<const BoundaryParticle> boundary, Scalar h) {
    m_boundaryCells.clear();
    for (size_t i = 0; i < boundary.size(); ++i) {
        const Vector3i coord = (boundary[i].position / h).array().floor().cast<int>();
        m_boundaryCells[coord].push_back(i);
    }
}

void NeighborSearch::findNeighbors(
    std::vector<Particle> &particles, Scalar h, std::span<const BoundaryParticle> boundary
) {
    const size_t oldSize = m_particleCells.size();
    for (size_t i = particles.size(); i < oldSize; ++i) removeFromCell(i);
    m_particleCells.resize(particles.size());

    for (size_t i = 0; i < particles.size(); ++i) {
        const Vector3i coord = (particles[i].position / h).array().floor().cast<int>();
        if (i < oldSize) {
            if (coord == m_particleCells[i]) continue;
            removeFromCell(i);
        }
        const auto [entry, inserted] = m_slotByKey.try_emplace(coord, m_cells.size());
        if (inserted) m_cells.push_back({coord, {}});
        auto &members = m_cells[entry->second].indices;
        members.insert(std::lower_bound(members.begin(), members.end(), i), i);
        m_particleCells[i] = coord;
    }

    // The grid is read-only here. Each occupied cell owns its particles' neighbor lists.
    const int workers = workerCount(particles.size());
#pragma omp parallel for schedule(static) num_threads(workers) if (workers > 1)
    for (size_t slot = 0; slot < m_cells.size(); ++slot) {
        const Cell &cell = m_cells[slot];
        // Visit fluid then wall samples in each cell to preserve the summation order.
        struct Candidates {
            std::span<const size_t> fluid, wall;
        };
        std::array<Candidates, 27> candidates;
        size_t count = 0;
        for (int dx = -1; dx <= 1; ++dx) {
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dz = -1; dz <= 1; ++dz) {
                    const Vector3i coord = cell.coordinates + Vector3i(dx, dy, dz);
                    const auto fluid = m_slotByKey.find(coord);
                    const auto wall = m_boundaryCells.find(coord);
                    if (fluid == m_slotByKey.end() && wall == m_boundaryCells.end()) continue;
                    auto &c = candidates[count++];
                    if (fluid != m_slotByKey.end()) c.fluid = m_cells[fluid->second].indices;
                    if (wall != m_boundaryCells.end()) c.wall = wall->second;
                }
            }
        }

        for (size_t index : cell.indices) {
            Particle &i = particles[index];
            i.neighbors.clear();
            for (size_t k = 0; k < count; ++k) {
                for (size_t j : candidates[k].fluid)
                    if ((i.position - particles[j].position).squaredNorm() < h * h)
                        i.neighbors.push_back(j);
                for (size_t j : candidates[k].wall)
                    if ((i.position - boundary[j].position).squaredNorm() < h * h)
                        i.neighbors.push_back(particles.size() + j);
            }
        }
    }
}

// Read velocity and pressure by reference so each OpenMP pass only reads the field it needs.
struct Neighbor {
    const Vector3 &position;
    const Vector3 &velocity;
    Scalar mass, density;
    const Scalar &pressure;
    bool isBoundary;
};

Neighbor neighbor(const Simulation &sim, size_t index) {
    if (index < sim.particles.size()) {
        const Particle &p = sim.particles[index];
        return {p.position, p.velocity, p.mass, p.density, p.pressure, false};
    }
    static const Vector3 zeroVelocity = Vector3::Zero();
    static constexpr Scalar zeroPressure = 0;
    const auto &b = sim.boundary[index - sim.particles.size()];
    return {b.position, zeroVelocity, b.mass, sim.parameters.restDensity, zeroPressure, true};
}

// TODO figure out why this diverges
constexpr bool UseDensityCorrection = false;
constexpr Scalar Pi = std::numbers::pi_v<Scalar>;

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

// Rebuild after motion, emission, or removal; reuse neighbors during pressure solves.
void updateDensityAndFactor(Simulation &sim) {
    gpuPressure().invalidateGeometry();
    const auto &params = sim.parameters;
    sim.neighbor_search.findNeighbors(sim.particles, params.kernelRadius(), sim.boundary);
    for (Particle &i : sim.particles) {
        if constexpr (UseDensityCorrection) {
            Vector3 boundaryGradientSum = Vector3::Zero();
            Vector3 fluidGradientSum = Vector3::Zero();
            Vector3 boundaryMassGradientSum = Vector3::Zero();
            Vector3 fluidMassGradientSum = Vector3::Zero();
            Scalar squaredGradientSum = 0.0;

            i.density = 0.0;
            for (const size_t index : i.neighbors) {
                const Neighbor j = neighbor(sim, index);
                const Vector3 r = i.position - j.position;
                i.density += j.mass * cubicSplineKernel(r, params.kernelRadius());

                const Vector3 gradient = kernelGradient(i.position - j.position, params.kernelRadius());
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
                const Neighbor j = neighbor(sim, index);
                const Vector3 r = i.position - j.position;
                i.density += j.mass * cubicSplineKernel(r, params.kernelRadius());

                const Vector3 gradient = kernelGradient(i.position - j.position, params.kernelRadius());
                const Vector3 massGradient = j.mass * gradient;
                gradientSum += gradient;
                squaredGradientSum += massGradient.squaredNorm();
            }
            // Isolated particles cannot support a pressure correction.
            const Scalar denominator = gradientSum.squaredNorm() + squaredGradientSum;
            i.factor = denominator > 1e-12f ? i.density * i.density / denominator : 0.0;
        }
    }
}

// positive means neighbours are moving together (compression), Equation 80.
Scalar densityRate(const Particle &i, const Simulation &sim) {
    const auto &params = sim.parameters;
    Scalar rate = 0.0;
    for (const size_t index : i.neighbors) {
        const Neighbor j = neighbor(sim, index);
        rate += j.mass * (i.velocity - j.velocity).dot(kernelGradient(i.position - j.position, params.kernelRadius()));
    }
    return rate;
}

// Algorithms 5 and 4 share the correction loop, only their source term differs,
// correctDensity bool switches between the algorithms , true => predicted density error, false => density time
// derivative.
SolverInfo solvePressureCPU(Simulation &sim, const Scalar dt, const bool correctDensity) {
    auto &particles = sim.particles;
    const auto &params = sim.parameters;
    SolverInfo info;

    const int workers = workerCount(particles.size());

    const int minIterations = correctDensity ? 2 : 1;
    const Scalar tolerance = correctDensity ? params.densityTolerance : params.divergenceTolerance;
    while (true) {
        Scalar totalError = 0;
        // Compute ALL pressures before changing ANY velocity.
#pragma omp parallel for schedule(static) num_threads(workers) if (workers > 1) reduction(+:totalError)
        for (Particle &i : particles) {
            const Scalar rate = densityRate(i, sim);
            const Scalar residual = correctDensity ? i.density + dt * rate - params.restDensity // Equation 82
                                                   : rate;                                      // Equation 80
            // Free-surface choice: correct compression only, avoiding attraction.
            const Scalar error = std::max<Scalar>(residual, 0.0);
            totalError += error / params.restDensity;
            const Scalar scale = correctDensity ? dt * dt : dt;
            i.pressure = error * i.factor / scale; // Equation 81 or 79
        }
        info.error = totalError / particles.size();
        if (info.iterations >= minIterations && info.error <= tolerance)
            break;
        if (info.iterations >= params.maxIterations)
            break; // report residual even if unsolved

        // Symmetric pressure gradient. Pressures and positions are fixed here,
        // so each velocity can be updated without affecting another correction.
#pragma omp parallel for schedule(static) num_threads(workers) if (workers > 1)
        for (Particle &i : particles) {
            Vector3 acceleration = Vector3::Zero();

            if constexpr (UseDensityCorrection) {
                Vector3 boundaryGradientSum = Vector3::Zero();
                Vector3 boundaryMassGradientSum = Vector3::Zero();
                Vector3 fluidGradientSum = Vector3::Zero();
                for (const size_t index : i.neighbors) {
                    const Neighbor j = neighbor(sim, index);
                    const Vector3 gradient = kernelGradient(i.position - j.position, params.kernelRadius());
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
                    const Neighbor j = neighbor(sim, index);
                    const Vector3 gradient = kernelGradient(i.position - j.position, params.kernelRadius());
                    acceleration -= j.mass *
                                    (i.pressure / (i.density * i.density) + j.pressure / (j.density * j.density)) *
                                    gradient;
                }
            }

            i.velocity += dt * acceleration;
        }
        ++info.iterations;
    }
    return info;
}

// Both DFSPH solves (Algorithms 4 and 5) use the same backend.
SolverInfo solvePressure(Simulation &sim, Scalar dt, bool correctDensity) {
    SolverInfo info;
    if (sim.particles.empty()) return info;
#ifdef SPH_GPU
    if (gpuPressure().solve(sim, dt, correctDensity, info)) return info;
#endif
    return solvePressureCPU(sim, dt, correctDensity);
}

void Simulation::init(std::optional<size_t> initialCount) {
    particles.clear();
    boundary.clear();

    emissions.clear();
    emissions.resize(scene.emitters.size());

    time = 0;

    densityInfo = SolverInfo();
    divergenceInfo = SolverInfo();

    for (const Collider &collider : scene.colliders) {
        const auto samples = collider.sample(parameters.kernelRadius(), parameters.restDensity);
        boundary.reserve(boundary.size() + samples.size());
        for (const Particle &p : samples) boundary.push_back({collider.transform * p.position, p.mass});
    }
    neighbor_search.setBoundary(boundary, parameters.kernelRadius());
    // Seed once-only volumes at frame zero. Repeating sources start on the first step.
    for (size_t i = 0; i < scene.emitters.size(); ++i) {
        const Emitter &emitter = scene.emitters[i];
        if (emitter.emissionInterval != Emitter::once) continue;
        const auto seed = emitter.sample(parameters.restDensity, parameters.particleSpacing);
        const size_t count = std::min(initialCount.value_or(seed.size()), seed.size());
        particles.insert(particles.end(), seed.begin(), seed.begin() + count);
        if (initialCount) *initialCount -= count;
        ++emissions[i];
    }
    // Initialize the GPU after sampling. Some drivers consume the RNG used by blue_noise.
    gpuPressure().invalidateBoundary();
    updateDensityAndFactor(*this);
}

void Simulation::emitFluidParticles() {
    bool wasEmitted = false;
    for (int i = 0; i < scene.emitters.size(); ++i) {
        const Emitter &emitter = scene.emitters.at(i);
        size_t &emissionCount = emissions.at(i);
        if (emissionCount * emitter.emissionInterval <= time) {
            auto emitted = emitter.sample(parameters.restDensity, parameters.particleSpacing);
            const Scalar minDistance = 0.8f * parameters.particleSpacing;
            std::erase_if(emitted, [&](const Particle &site) {
                return std::ranges::any_of(fluid(), [&](const Particle &p) {
                    return (p.position - site.position).squaredNorm() < minDistance * minDistance;
                });
            });
            particles.insert(particles.end(), emitted.begin(), emitted.end());
            wasEmitted = true;
            ++emissionCount;
        }
    }

    if (wasEmitted) {
        updateDensityAndFactor(*this);
    }
}

Scalar Simulation::step(const Scalar maxDt) {
    emitFluidParticles();

    int workers = workerCount(particles.size());

    Scalar maxSpeed = 0;
#pragma omp parallel for schedule(static) num_threads(workers) if (workers > 1) reduction(max:maxSpeed)
    for (Particle &i : particles) {
        i.acceleration = parameters.gravity;
        for (const size_t index : i.neighbors) {
            if (index >= particles.size()) continue;
            const Particle &j = particles[index];

            const Vector3 r = i.position - j.position;
            const Scalar distance = r.norm();
            if (distance == 0.0 || distance >= parameters.kernelRadius())
                continue;
            // Viscosity coefficient times the velocity Laplacian (Equation 23).
            i.acceleration -= 2.0 * parameters.viscosity * (j.mass / j.density) * (i.velocity - j.velocity) *
                              kernelGradient(r, parameters.kernelRadius()).norm() / distance;
        }
        maxSpeed = std::max(maxSpeed, (i.velocity + maxDt * i.acceleration).norm());
    }

    // Equation 33: cap each requested substep by the CFL travel distance.
    const Scalar dt = maxSpeed > 0 ? std::min(maxDt, 0.4f * parameters.particleSpacing / maxSpeed) : maxDt;
    for (Particle &i : particles)
        i.velocity += dt * i.acceleration;

    densityInfo = solvePressure(*this, dt, true); // Algorithm 5, constant density solver
    // Maintain each inlet velocity through the first 1.5 spacings before advection.
    for (const Emitter &inlet : scene.emitters) {
        if (inlet.emissionInterval == Emitter::once || inlet.emissionVelocity.isZero(0)) continue;
        const Vector3 downstream = inlet.emissionVelocity.normalized();
        for (Particle &p : particles) {
            if ((p.position - inlet.transform.translation()).dot(downstream) < 1.5f * parameters.particleSpacing)
                p.velocity = inlet.emissionVelocity;
        }
    }
    for (Particle &i : particles) {
        i.position += dt * i.velocity;
    }
    if (!scene.killPlanes.empty() || !scene.killBoxes.empty()) {
        std::erase_if(particles, [&](const Particle &p) { return scene.removes(p.position); });
    }
    updateDensityAndFactor(*this);
    divergenceInfo = solvePressure(*this, dt, false); // Algorithm 4, divergence-free solver
    time += dt;
    return dt;
}

void Simulation::advanceTo(const double targetTime, const Scalar maxDt) {
    while (time < targetTime) {
        const Scalar remaining = static_cast<Scalar>(targetTime - time);
        // Split a short remainder evenly to avoid a near-zero final pressure timestep.
        const bool last = remaining <= maxDt * (1 + 1e-5f);
        const Scalar requested = last ? remaining : std::min(maxDt, remaining / 2);
        if (step(requested) == requested && last) time = targetTime;
    }
}
