#include "scene_preset.h"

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
        .emissionInterval = std::numeric_limits<float>::max(),
        .emissionVelocity = Vector3::Zero(),
    };

    return Scene {
        .emitters = { fluid },
        .colliders = { collider },
    };
}

Scene setupScene(const ScenePreset preset) {
    switch (preset) {
    case ScenePreset::Cube:
        return setupCubeScene();
    default:
        throw std::runtime_error("Invalid scene");
    }
}