#include "scene_preset.h"

namespace {

Mesh boxMesh(Vector3 extents) {
    Mesh mesh;
    mesh.vertices.resize(8, Eigen::NoChange);
    mesh.vertices <<
        // clang-format off
        Eigen::RowVector3<Scalar>(0, 0, 0),
        Eigen::RowVector3<Scalar>(0, 0, extents.z()),
        Eigen::RowVector3<Scalar>(0, extents.y(), 0),
        Eigen::RowVector3<Scalar>(0, extents.y(), extents.z()),
        Eigen::RowVector3<Scalar>(extents.x(), 0, 0),
        Eigen::RowVector3<Scalar>(extents.x(), 0, extents.z()),
        Eigen::RowVector3<Scalar>(extents.x(), extents.y(), 0),
        Eigen::RowVector3<Scalar>(extents.x(), extents.y(), extents.z());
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

    return mesh;
}

Scene setupCubeScene() {
    Transform3 colliderTransform = Transform3::Identity();
    colliderTransform.translate(Vector3(-0.1, 0, -0.1));
    Collider collider {
        .mesh = boxMesh(Vector3::Ones() * 1.2),
        .transform = colliderTransform,
        .samplingRadiusFactor = 0.2,
        .massCoefficient = 0.7,
    };

    Transform3 fluidTransform = Transform3::Identity();
    fluidTransform.translate(Vector3(0.1, 0.5, 0.1));
    const Vector3 bounds = Vector3::Ones() * 0.8;
    Emitter fluid {
        .bounds = bounds,
        .transform = fluidTransform,
        .emissionInterval = Emitter::once,
        .emissionVelocity = Vector3::Zero(),
    };

    return Scene {
        .emitters = { fluid },
        .colliders = { collider },
    };
}

Emitter boxEmitter(Vector3 origin, Vector3 bounds, Vector3 velocity, Scalar interval = Emitter::once) {
    return {bounds, Transform3(Eigen::Translation3f(origin)), interval, velocity};
}

Scene setupWaterfallScene(Scalar spacing) {
    Scene scene;
    scene.colliders.push_back({boxMesh(Vector3::Constant(1.2f)), Transform3::Identity(), 0.25f, 0.7f});
    Mesh ledge;
    ledge.vertices.resize(4, 3);
    ledge.vertices << 0, 0.65f, 0,  0, 0.65f, 1.2f,  0.45f, 0.65f, 1.2f,  0.45f, 0.65f, 0;
    ledge.faces.resize(2, 3);
    ledge.faces << 0, 1, 2,  0, 2, 3;
    scene.colliders.push_back({ledge, Transform3::Identity(), 0.25f, 0.7f});
    const Vector3 velocity(0.7f, 0, 0);
    scene.emitters.push_back(boxEmitter({1.5f * spacing, 0.65f + spacing / 2, 0.2f}, {0.4f, 0.4f, 0.8f}, velocity));
    scene.emitters.push_back(boxEmitter({spacing / 2, 0.65f + spacing / 2, 0.2f}, {spacing, 0.4f, 0.8f}, velocity, spacing / velocity.x()));
    return scene;
}

Scene setupWintiwelleScene(Scalar spacing, std::optional<size_t> initialCount) {
    Scene scene;
    scene.colliders.push_back({Mesh::readObj(WINTIWELLE_CHANNEL_OBJ), Transform3::Identity(), 0.25f, 0.7f});

    // The seeded pool and inlet both start one spacing above the CAD bed.
    const size_t columns = static_cast<size_t>(5.0f / spacing);
    const size_t slices = static_cast<size_t>(2.4f / spacing);
    const Scalar marginZ = (5.0f - columns * spacing) / 2;
    const Scalar marginX = (2.4f - slices * spacing) / 2;
    Scalar depth = std::max(0.26f, spacing);
    if (initialCount) {
        const size_t perLayer = slices * columns;
        const size_t layers = (*initialCount + perLayer - 1) / perLayer;
        depth = layers * spacing;
    }
    scene.emitters.push_back(boxEmitter({66.5f + marginX, spacing / 2, 4 + marginZ}, {2.4f, depth, 5}, Vector3::Zero()));
    const Vector3 inflow(1.8f, 0, 0);
    const Scalar inletRows = std::max(1.0f, std::round(0.30f / spacing));
    scene.emitters.push_back(boxEmitter({16, 2.5f + spacing / 2, 9.35f + marginZ},
                                        {spacing, inletRows * spacing, 5}, inflow, spacing / inflow.x()));

    scene.killPlanes.push_back({{0, -0.5f, 0}, -Vector3::UnitY()});
    // The long face follows the downstream lip between its two CAD endpoints.
    const Vector3 lipStart(63.543209f, 0, 2.098997f);
    const Vector3 lip(8.292142f, 0, -1.868176f);
    Eigen::Isometry3f box = Eigen::Isometry3f::Identity();
    box.linear().col(0) = lip.normalized();
    box.linear().col(2) = lip.normalized().cross(Vector3::UnitY());
    const Vector3 halfExtents(lip.norm() / 2, 8, 4);
    box.translation() = lipStart + lip / 2 - box.linear().col(2) * halfExtents.z();
    scene.killBoxes.push_back({box.inverse(), halfExtents});
    return scene;
}
} // namespace

size_t defaultParticleCount(ScenePreset preset) {
    if (preset == ScenePreset::Cube) return 2048;
    if (preset == ScenePreset::Waterfall) return 128;
    return 512;
}

Scalar presetSpacing(ScenePreset preset, size_t count) {
    if (preset == ScenePreset::Wintiwelle)
        return std::min(0.26f, std::cbrt(2.4f * 5 * 0.26f / count));
    const bool waterfall = preset == ScenePreset::Waterfall;
    const double cells = std::ceil(std::cbrt(count / (waterfall ? 2.0 : 1.0)));
    return (waterfall ? 0.4f : 0.8f) / cells;
}

Scene setupScene(ScenePreset preset, Scalar spacing, std::optional<size_t> count) {
    switch (preset) {
    case ScenePreset::Cube: return setupCubeScene();
    case ScenePreset::Waterfall: return setupWaterfallScene(spacing);
    case ScenePreset::Wintiwelle: return setupWintiwelleScene(spacing, count);
    }
    throw std::runtime_error("Invalid scene");
}
