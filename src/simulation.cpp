#include "simulation.h"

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