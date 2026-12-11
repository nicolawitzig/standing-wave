#include "simulation.h"

#include "gpu_pressure/gpu.h"

unsigned int Particle::s_nextParticleId = 0;

void NeighborSearch::findNeighbors(std::vector<Particle> &particles, const Scalar h, bool queryBoundary) {

    Vector3 aabbMin = Vector3::Zero();
    Vector3 aabbMax = Vector3::Zero();
    for (const Particle &particle : particles) {
        aabbMin = aabbMin.cwiseMin(particle.position);
        aabbMax = aabbMax.cwiseMax(particle.position);
    }

    const Vector3 domainSize = aabbMax - aabbMin;

    const Vector3i n = (domainSize / h).array().ceil().cast<int>().max(1);
    auto cellOf = [&n, h, &aabbMin](const Vector3 &position) -> Eigen::Vector3i {
        const Eigen::Array3i bin = ((position - aabbMin) / h).array().floor().cast<int>();
        return bin.max(0).min(n.array() - 1);
    };
    auto cellIndex = [&n](int x, int y, int z) { return (static_cast<size_t>(x) * n.y() + y) * n.z() + z; };

    // Reuse cell storage across steps. Only slots assigned during this rebuild are active.
    m_slotByKey.clear();
    for (size_t j = 0; j < particles.size(); ++j) {
        const auto coord = cellOf(particles[j].position);
        const size_t key = cellIndex(coord.x(), coord.y(), coord.z());
        const auto [entry, inserted] = m_slotByKey.try_emplace(key, m_slotByKey.size());
        const size_t slot = entry->second;
        if (inserted) {
            if (slot == m_cells.size())
                m_cells.emplace_back();
            m_cells[slot].coordinates = coord;
            m_cells[slot].particles.clear();
        }
        m_cells[slot].particles.push_back(j);
    }

    // The grid is read-only here. Each occupied cell owns its particles' neighbor lists.
    const int workers = workerCount(particles.size());
#pragma omp parallel for schedule(static) num_threads(workers) if (workers > 1)
    for (size_t slot = 0; slot < m_slotByKey.size(); ++slot) {
        const Cell &cell = m_cells[slot];
        // Fluid is stored first, so this cell can contain only boundary samples.
        if (!queryBoundary && particles[cell.particles.front()].isBoundary) continue;
        const auto &coord = cell.coordinates;
        // All particles in this cell share the same 3 x 3 x 3 stencil.
        std::array<size_t, 27> candidateSlots;
        size_t count = 0;
        const Eigen::Vector3i first = (coord.array() - 1).max(0);
        const Eigen::Vector3i last = (coord.array() + 1).min(n.array() - 1);
        for (int x = first.x(); x <= last.x(); ++x) {
            for (int y = first.y(); y <= last.y(); ++y) {
                for (int z = first.z(); z <= last.z(); ++z) {
                    const auto entry = m_slotByKey.find(cellIndex(x, y, z));
                    if (entry != m_slotByKey.end())
                        candidateSlots[count++] = entry->second;
                }
            }
        }

        for (size_t index : cell.particles) {
            Particle &i = particles[index];
            if (!queryBoundary && i.isBoundary) break;
            i.neighbors.clear();
            for (size_t k = 0; k < count; ++k) {
                for (size_t j : m_cells[candidateSlots[k]].particles) {
                    // Strict spherical support, including the particle itself.
                    if ((i.position - particles[j].position).squaredNorm() < h * h)
                        i.neighbors.push_back(j);
                }
            }
        }
    }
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
void updateDensityAndFactor(
    std::vector<Particle> &particles, NeighborSearch &search, const SimulationParameters &params
) {
    gpuPressure().invalidateGeometry();
    search.findNeighbors(particles, params.kernelRadius(), false);
    for (Particle &i : particles) {
        if (i.isBoundary) {
            i.density = params.restDensity;
            continue;
        }
        if constexpr (UseDensityCorrection) {
            Vector3 boundaryGradientSum = Vector3::Zero();
            Vector3 fluidGradientSum = Vector3::Zero();
            Vector3 boundaryMassGradientSum = Vector3::Zero();
            Vector3 fluidMassGradientSum = Vector3::Zero();
            Scalar squaredGradientSum = 0.0;

            i.density = 0.0;
            for (const size_t index : i.neighbors) {
                const Particle &j = particles[index];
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
                const Particle &j = particles[index];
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
Scalar densityRate(const Particle &i, const std::vector<Particle> &particles, const SimulationParameters &params) {
    Scalar rate = 0.0;
    for (const size_t index : i.neighbors) {
        const Particle &j = particles[index];
        rate += j.mass * (i.velocity - j.velocity).dot(kernelGradient(i.position - j.position, params.kernelRadius()));
    }
    return rate;
}

// Algorithms 5 and 4 share the correction loop, only their source term differs,
// correctDensity bool switches between the algorithms , true => predicted density error, false => density time
// derivative.
SolverInfo solvePressureCPU(
    std::vector<Particle> &particles, const SimulationParameters &params, const Scalar dt, const bool correctDensity
) {
    SolverInfo info;
    if (particles.empty())
        return info;

    const int workers = workerCount(particles.size());

    const int minIterations = correctDensity ? 2 : 1;
    const Scalar tolerance = correctDensity ? params.densityTolerance : params.divergenceTolerance;
    while (true) {
        Scalar totalError = 0;
        // Compute ALL pressures before changing ANY velocity.
        size_t numFluidParticles = 0;
#pragma omp parallel for schedule(static) num_threads(workers) if (workers > 1) reduction(+:totalError,numFluidParticles)
        for (Particle &i : particles) {
            if (i.isBoundary)
                continue;

            const Scalar rate = densityRate(i, particles, params);
            const Scalar residual = correctDensity ? i.density + dt * rate - params.restDensity // Equation 82
                                                   : rate;                                      // Equation 80
            // Free-surface choice: correct compression only, avoiding attraction.
            const Scalar error = std::max<Scalar>(residual, 0.0);
            totalError += error / params.restDensity;
            const Scalar scale = correctDensity ? dt * dt : dt;
            i.pressure = error * i.factor / scale; // Equation 81 or 79

            ++numFluidParticles;
        }
        if (!numFluidParticles) return info;
        info.error = totalError / numFluidParticles;
        if (info.iterations >= minIterations && info.error <= tolerance)
            break;
        if (info.iterations >= params.maxIterations)
            break; // report residual even if unsolved

        // Symmetric pressure gradient. Pressures and positions are fixed here,
        // so each velocity can be updated without affecting another correction.
#pragma omp parallel for schedule(static) num_threads(workers) if (workers > 1)
        for (Particle &i : particles) {
            if (i.isBoundary)
                continue;

            Vector3 acceleration = Vector3::Zero();

            if constexpr (UseDensityCorrection) {
                Vector3 boundaryGradientSum = Vector3::Zero();
                Vector3 boundaryMassGradientSum = Vector3::Zero();
                Vector3 fluidGradientSum = Vector3::Zero();
                for (const size_t index : i.neighbors) {
                    const Particle &j = particles[index];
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
                    const Particle &j = particles[index];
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
SolverInfo solvePressure(
    std::vector<Particle> &particles, const SimulationParameters &params, const Scalar dt, bool correctDensity
) {
    SolverInfo info;
    if (particles.empty())
        return info;
#ifdef SPH_GPU
    if (gpuPressure().solve(
            particles,
            params.kernelRadius(),
            dt,
            params.restDensity,
            correctDensity,
            correctDensity ? params.densityTolerance : params.divergenceTolerance,
            params.maxIterations,
            info
        ))
        return info;
#endif
    return solvePressureCPU(particles, params, dt, correctDensity);
}

void Simulation::init(std::optional<size_t> initialCount) {
    particles.clear();

    emissions.clear();
    emissions.resize(scene.emitters.size());

    time = 0;

    densityInfo = SolverInfo();
    divergenceInfo = SolverInfo();

    for (const Collider &collider : scene.colliders) {
        std::vector colliderParticles =
            collider.sample(parameters.kernelRadius(), parameters.restDensity, neighbor_search);
        for (Particle &particle : colliderParticles) {
            particle.position = collider.transform * particle.position;
        }
        particles.insert(particles.end(), colliderParticles.begin(), colliderParticles.end());
    }
    boundaryCount = particles.size();
    // Seed once-only volumes at frame zero. Repeating sources start on the first step.
    for (size_t i = 0; i < scene.emitters.size(); ++i) {
        const Emitter &emitter = scene.emitters[i];
        if (emitter.emissionInterval != Emitter::once) continue;
        const auto seed = emitter.sample(parameters.restDensity, parameters.particleSpacing);
        const size_t count = std::min(initialCount.value_or(seed.size()), seed.size());
        particles.insert(particles.end() - boundaryCount, seed.begin(), seed.begin() + count);
        if (initialCount) *initialCount -= count;
        ++emissions[i];
    }
    updateDensityAndFactor(particles, neighbor_search, parameters);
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
            particles.insert(particles.end() - boundaryCount, emitted.begin(), emitted.end());
            wasEmitted = true;
            ++emissionCount;
        }
    }

    if (wasEmitted) {
        updateDensityAndFactor(particles, neighbor_search, parameters);
    }
}
Scalar Simulation::step(const Scalar maxDt) {
    emitFluidParticles();

    int workers = workerCount(particles.size());

    Scalar maxSpeed = 0;
#pragma omp parallel for schedule(static) num_threads(workers) if (workers > 1) reduction(max:maxSpeed)
    for (Particle &i : particles) {
        if (i.isBoundary)
            continue;

        i.acceleration = parameters.gravity;
        for (const size_t index : i.neighbors) {
            const Particle &j = particles[index];
            if (j.isBoundary)
                continue;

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

    densityInfo = solvePressure(particles, parameters, dt, true); // Algorithm 5, constant density solver
    // Maintain each inlet velocity through the first 1.5 spacings before advection.
    for (const Emitter &inlet : scene.emitters) {
        if (inlet.emissionInterval == Emitter::once || inlet.emissionVelocity.isZero(0)) continue;
        const Vector3 downstream = inlet.emissionVelocity.normalized();
        for (Particle &p : particles) {
            if (p.isBoundary) break;
            if ((p.position - inlet.transform.translation()).dot(downstream) < 1.5f * parameters.particleSpacing)
                p.velocity = inlet.emissionVelocity;
        }
    }
    for (Particle &i : particles) {
        if (i.isBoundary) break;
        i.position += dt * i.velocity;
    }
    if (!scene.killPlanes.empty() || !scene.killBoxes.empty()) {
        const auto end = particles.end() - boundaryCount;
        particles.erase(std::remove_if(particles.begin(), end, [&](const Particle &p) {
            return scene.removes(p.position);
        }), end);
    }
    updateDensityAndFactor(particles, neighbor_search, parameters);
    divergenceInfo = solvePressure(particles, parameters, dt, false); // Algorithm 4, divergence-free solver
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
