#include "mesh_smoothing.h"
 
#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <utility>
 
#include "grid.h"
#include "simulation.h"

namespace sw {
namespace {
 
struct ParticleCellList {
    void build(const ParticleSet& particles, double support_radius) {
        const sw::Aabb bounds = particles.paddedBounds(support_radius);
        grid_ = Grid(bounds, support_radius);   
        nx_ = grid_.nx(); ny_ = grid_.ny(); nz_ = grid_.nz();
        cells_.assign(nx_ * ny_ * nz_, {});
        positions_ = &particles.positions;
 
        for (size_t i = 0; i < particles.positions.cols(); i++){
            int x = std::clamp( int(std::floor((particles.positions.col(i).x()- grid_.origin().x()) / grid_.dx())), 0, nx_-1);
            int y = std::clamp( int(std::floor((particles.positions.col(i).y()- grid_.origin().y()) / grid_.dx())), 0, ny_-1);
            int z = std::clamp( int(std::floor((particles.positions.col(i).z()- grid_.origin().z()) / grid_.dx())), 0, nz_-1);
            cells_[x*ny_*nz_ + y*nz_ + z].push_back(i); 
        }
    }
 
    std::vector<int> neighbors(const Eigen::Vector3d& x, double radius) const {
        std::vector<int> neighbours;
        const double r2 = radius * radius;
        int hi[3]; int lo[3];
        grid_.cellRange(x, radius, lo, hi);
        for (int a = lo[0]; a <= hi[0]; a++){
            for (int b = lo[1]; b <= hi[1]; b++){
                for (int c = lo[2]; c <= hi[2]; c++){
                    for (int i : cells_[a*ny_*nz_ + b*nz_ + c]){
                        if (((*positions_).col(i) - x).squaredNorm() <= r2)
                            neighbours.push_back(i);
                    }
                }
            }
        }
        return neighbours;
    }
 
    double countNeighbors(const Eigen::Vector3d& x, double radius) const {
        std::vector<int> neighbours;
        const double r2 = radius * radius;
        int hi[3]; int lo[3];
        double count = 0;
        grid_.cellRange(x, radius, lo, hi);
        for (int a = lo[0]; a <= hi[0]; a++){
            for (int b = lo[1]; b <= hi[1]; b++){
                for (int c = lo[2]; c <= hi[2]; c++){
                    for (int i : cells_[a*ny_*nz_ + b*nz_ + c]){
                        double distance = ((*positions_).col(i) - x).squaredNorm();
                        if (distance <= r2)
                            count += (1.0 - std::sqrt(distance) / radius); // temporal coherence Eq. (11)
                    }
                }
            }
        }
        return count;
    }
 
private:
    Grid grid_;
    int nx_ = 0, ny_ = 0, nz_ = 0;
    std::vector<std::vector<int>> cells_;
    const Eigen::Matrix3Xd* positions_ = nullptr;   
};
 
// builds adjacency list of the mesh
std::vector<std::vector<int>> build_adjacency(const Triangle_Mesh& mesh){
    std::vector<std::vector<int>> adj(mesh.numVertices(), std::vector<int>());
    for (const auto&  t : mesh.triangles){
        for (int e = 0; e < 3; e++){
            int a = t[e];
            int b = t[(e+1)%3];
            adj[a].push_back(b);
            adj[b].push_back(a);
        }
    }
 
    for (std::vector<int>& v : adj){ // edges shared between triangles add duplicate adjacency
        std::sort(v.begin(), v.end());
        v.erase(std::unique(v.begin(), v.end()), v.end());
    }
    return adj;
}
 
// Eq. (6): neighbor count per particle
std::vector<double> compute_neighbor_counts(const ParticleSet& particles, const ParticleCellList& cellList, double support_radius){
    std::vector<double> neighbor_counts(particles.size());
    for (Eigen::Index i = 0; i < particles.positions.cols(); i++) 
        neighbor_counts[i] = cellList.countNeighbors(particles.positions.col(i), support_radius) - 1;
    return neighbor_counts;
}
 
// Eq. (7) + (8) + (9): interpolate to vertices, normalize, clamp to [0,1], add smoothstep
std::vector<double> compute_vertex_weights(const Triangle_Mesh& mesh, const ParticleSet& particles, const double supportRadius, const ParticleCellList& cellList, const std::vector<double>& counts, const std::vector<double>& volumes, double N_HS){
    std::vector<double> weights(mesh.numVertices());
    for (size_t i = 0; i < mesh.numVertices(); i++){
        const auto& vertex = mesh.vertices[i];
        std::vector<int> neighbors = cellList.neighbors(vertex, supportRadius);
        double num = 0; double den = 0;
        for (int n : neighbors){
            double val = volumes[n] * cubicSplineKernel((particles.positions.col(n) - vertex).cast<Scalar>(), supportRadius);
            den += val; num += val*counts[n];
        }
        double N = (den > 0.0) ? num / den : 0.0;   // Eq. (7)
        double weight = std::min(N / N_HS, 1.0);  // Eq. (8)
        weight = 6*std::pow(weight, 5) - 15*std::pow(weight, 4) + 10*std::pow(weight, 3); // Eq. (9)
        weights[i] = weight;
    }
    return weights;
}
 
// weighted Laplacian iterations
void laplacian_smooth(Triangle_Mesh& mesh, const std::vector<std::vector<int>>& adj, const std::vector<double>& weights, int iterations){
    std::vector<Eigen::Vector3d> cur  = mesh.vertices;
    std::vector<Eigen::Vector3d> next = mesh.vertices;  
 
    for (int it = 0; it < iterations; it++){
        for (size_t i = 0; i < mesh.numVertices(); i++){
            if (adj[i].empty()) continue;
            const auto& old = cur[i];
            Eigen::Vector3d delta_x = Eigen::Vector3d::Zero();
            for (int neighbor : adj[i]){
                delta_x += (cur[neighbor] - old);
            }
            delta_x /= double(adj[i].size());
            next[i]=old + delta_x * weights[i];
        }
        std::swap(cur, next);
    }
    mesh.vertices = cur;
}
 
} // namespace
 
void smooth_mesh(Triangle_Mesh& mesh, const ParticleSet& particles, const double supportRadius, const std::vector<double>& volumes, double N_HS, int iterations){
    const auto adj = build_adjacency(mesh);
    ParticleCellList cellList;
    cellList.build(particles, supportRadius);
    std::vector<double> counts = compute_neighbor_counts(particles, cellList, supportRadius);
    std::vector<double> weights = compute_vertex_weights(mesh, particles, supportRadius, cellList, counts, volumes, N_HS);
    laplacian_smooth(mesh, adj, weights, iterations);
}
 
} // namespace sw