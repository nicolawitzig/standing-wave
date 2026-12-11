#include "vtk.h"

#include <fstream>

void writeFrame(
    const std::filesystem::path &folder, const size_t frame, const double time, std::span<const Particle> particles
) {
    std::filesystem::create_directories(folder);
    const auto path = folder / ("ParticleData_Fluid_" + std::to_string(frame) + ".vtk");
    std::ofstream out;
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.open(path, std::ios::binary);
    const size_t n = particles.size();
    out << "# vtk DataFile Version 4.1\nDFSPH at " << std::setprecision(17) << time
        << " s\nBINARY\nDATASET UNSTRUCTURED_GRID\nPOINTS " << n << " double\n";
    for (const Particle &p : particles)
        for (int axis = 0; axis < 3; ++axis)
            writeBigEndian(out, static_cast<double>(p.position[axis]));

    out << "\nCELLS " << n << " " << 2 * n << "\n";
    for (size_t i = 0; i < n; ++i) {
        writeBigEndian(out, 1u);
        writeBigEndian(out, static_cast<unsigned int>(i));
    }
    out << "\nCELL_TYPES " << n << "\n";
    for (size_t i = 0; i < n; ++i)
        writeBigEndian(out, 1u);

    out << "\nPOINT_DATA " << n << "\nSCALARS id unsigned_int 1\nLOOKUP_TABLE default\n";
    for (const Particle &p : particles)
        writeBigEndian(out, p.id);
    out << "\nFIELD FieldData 2\ndensity 1 " << n << " double\n";
    for (const Particle &p : particles)
        writeBigEndian(out, static_cast<double>(p.density));
    out << "\nvelocity 3 " << n << " double\n";
    for (const Particle &p : particles)
        for (int axis = 0; axis < 3; ++axis)
            writeBigEndian(out, static_cast<double>(p.velocity[axis]));
    out << '\n';
    out.close();
}
void writeScene(const std::filesystem::path &folder, const Simulation &simulation, ScenePreset preset) {
    std::filesystem::create_directories(folder);
    const auto &params = simulation.parameters;
    const Scalar spacing = params.particleSpacing;
    std::ofstream metadata;
    metadata.exceptions(std::ios::failbit | std::ios::badbit);
    metadata.open(folder / "params.txt");
    metadata << std::setprecision(17) << spacing / 2 << ' ' << params.restDensity * spacing * spacing * spacing << '\n';
    metadata.close();

    std::ofstream obj;
    obj.exceptions(std::ios::failbit | std::ios::badbit);
    obj.open(folder / (preset == ScenePreset::Wintiwelle ? "wave_channel.obj" : "scene.obj"));
    obj << std::setprecision(std::numeric_limits<Scalar>::max_digits10);
    size_t offset = 1;
    for (const auto &collider : simulation.scene.colliders) {
        for (const Vector3 &v : collider.mesh.vertices.rowwise())
            obj << "v " << (collider.transform * v).transpose() << '\n';
        for (const auto &f : collider.mesh.faces.rowwise())
            obj << "f " << f[0] + offset << ' ' << f[1] + offset << ' ' << f[2] + offset << '\n';
        offset += collider.mesh.vertices.rows();
    }
    obj.close();
}
