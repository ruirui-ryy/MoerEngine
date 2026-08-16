#include "scene/editing/SceneEditing.h"

#include "log/LogSystem.h"
#include "math/Function.h"
#include "scene/LogicalComponents.h"
#include "scene/Scene.h"

#include <algorithm>
#include <cmath>

namespace Moer::SceneEditing {

namespace {

constexpr float kPi = 3.14159265358979323846f;

entt::entity FindMainDirectionalLightEntity(const Scene& scene) {
    const auto& registry = scene.r();

    auto main_light_view = registry.view<ecs::CLightDirectional, ecs::CTagMainLight, ecs::CNode>();
    auto main_light_it   = main_light_view.begin();
    if (main_light_it != main_light_view.end()) {
        return *main_light_it;
    }

    auto fallback_view = registry.view<ecs::CLightDirectional, ecs::CNode>();
    auto fallback_it   = fallback_view.begin();
    if (fallback_it != fallback_view.end()) {
        return *fallback_it;
    }

    return entt::null;
}

entt::entity FindMainCameraEntity(const Scene& scene) {
    const auto& registry = scene.r();

    auto main_camera_view = registry.view<ecs::CCamera, ecs::CTagMainCamera>();
    auto main_camera_it   = main_camera_view.begin();
    if (main_camera_it != main_camera_view.end()) {
        return *main_camera_it;
    }

    auto fallback_view = registry.view<ecs::CCamera>();
    auto fallback_it   = fallback_view.begin();
    if (fallback_it != fallback_view.end()) {
        return *fallback_it;
    }

    return entt::null;
}

float3 SanitizeDirectionalLightDirection(const float3& direction, const float3& fallback_direction) {
    if (Lengthf(direction) <= 1e-5f) {
        return Normalizef(fallback_direction);
    }
    return Normalizef(direction);
}

float RadiansToDegrees(float radians) {
    return radians * (180.0f / kPi);
}

float WrapDegrees(float degrees) {
    float wrapped = std::fmod(degrees + 180.0f, 360.0f);
    if (wrapped < 0.0f) {
        wrapped += 360.0f;
    }
    return wrapped - 180.0f;
}

float3 YawPitchRollDegreesFromQuaternion(const Quaternion& rotation) {
    // R = Ry(yaw) * Rx(pitch) * Rz(roll), matching the setter below.
    const Matrix3x3f matrix = rotation.GetRotation();
    const float sin_pitch = std::clamp(-matrix[1][2], -1.0f, 1.0f);
    const float pitch     = std::asin(sin_pitch);
    const float cos_pitch = std::cos(pitch);

    float yaw  = 0.0f;
    float roll = 0.0f;
    if (std::abs(cos_pitch) > 1e-5f) {
        yaw  = std::atan2(matrix[0][2], matrix[2][2]);
        roll = std::atan2(matrix[1][0], matrix[1][1]);
    } else {
        // At the Euler singularity, preserve the represented direction and
        // choose the equivalent solution with zero roll.
        yaw = std::atan2(-matrix[2][0], matrix[0][0]);
    }

    return float3(
        WrapDegrees(RadiansToDegrees(yaw)),
        WrapDegrees(RadiansToDegrees(pitch)),
        WrapDegrees(RadiansToDegrees(roll))
    );
}

Quaternion QuaternionFromYawPitchRollDegrees(const float3& yaw_pitch_roll_degrees) {
    const float yaw = Angle::MakeFromDegree(
        WrapDegrees(yaw_pitch_roll_degrees.x)
    ).GetRadian();
    const float pitch = Angle::MakeFromDegree(
        std::clamp(yaw_pitch_roll_degrees.y, -89.9f, 89.9f)
    ).GetRadian();
    const float roll = Angle::MakeFromDegree(
        WrapDegrees(yaw_pitch_roll_degrees.z)
    ).GetRadian();

    const float cy = std::cos(yaw * 0.5f);
    const float sy = std::sin(yaw * 0.5f);
    const float cp = std::cos(pitch * 0.5f);
    const float sp = std::sin(pitch * 0.5f);
    const float cr = std::cos(roll * 0.5f);
    const float sr = std::sin(roll * 0.5f);

    // Closed form of Ry(yaw) * Rx(pitch) * Rz(roll). Avoid relying on
    // Quaternion::operator* here so the editor convention remains explicit.
    return Quaternion(
        cy * cp * cr + sy * sp * sr,
        cy * sp * cr + sy * cp * sr,
        sy * cp * cr - cy * sp * sr,
        cy * cp * sr - sy * sp * cr
    );
}

} // namespace

bool TryGetMainDirectionalLightDirection(const Scene& scene, float3& out_direction) {
    const entt::entity light_entity = FindMainDirectionalLightEntity(scene);
    if (light_entity == entt::null) {
        return false;
    }

    out_direction = Normalizef(scene.r().get<ecs::CLightDirectional>(light_entity).d_direction);
    return true;
}

bool SetMainDirectionalLightDirection(Scene& scene, const float3& direction) {
    const entt::entity light_entity = FindMainDirectionalLightEntity(scene);
    if (light_entity == entt::null) {
        return false;
    }

    const float3 current_direction =
        Normalizef(scene.r().get<ecs::CLightDirectional>(light_entity).d_direction);
    const float3 desired_direction = SanitizeDirectionalLightDirection(direction, current_direction);
    if (Lengthf(desired_direction - current_direction) <= 1e-4f) {
        return true;
    }

    scene.Patch<ecs::CNode>(light_entity, [&](ecs::CNode& c_node) {
        c_node.rotation = Quaternion(float3(0.f, 0.f, -1.f), desired_direction);
    });
    return true;
}

bool TryGetMainDirectionalLightYawPitchRollDegrees(
    const Scene& scene,
    float3&      out_yaw_pitch_roll_degrees
) {
    const entt::entity light_entity = FindMainDirectionalLightEntity(scene);
    if (light_entity == entt::null) {
        return false;
    }

    const auto local_transform = scene.TryGetNodeLocalTransform(light_entity);
    if (!local_transform.has_value()) {
        return false;
    }

    out_yaw_pitch_roll_degrees =
        YawPitchRollDegreesFromQuaternion(local_transform->rotation);
    return true;
}

bool SetMainDirectionalLightYawPitchRollDegrees(
    Scene&        scene,
    const float3& yaw_pitch_roll_degrees
) {
    const entt::entity light_entity = FindMainDirectionalLightEntity(scene);
    if (light_entity == entt::null) {
        return false;
    }

    return scene.SetNodeRotation(
        light_entity,
        QuaternionFromYawPitchRollDegrees(yaw_pitch_roll_degrees)
    );
}

bool TryGetMainCameraPose(const Scene& scene, float3& out_position, float3& out_front) {
    const entt::entity camera_entity = FindMainCameraEntity(scene);
    if (camera_entity == entt::null) {
        return false;
    }

    const Camera& camera = scene.r().get<ecs::CCamera>(camera_entity).camera;
    out_position         = camera.GetPosition();
    out_front            = camera.GetFront();
    return true;
}

bool AddPointLight(Scene& scene, const float3& position, const float3& color, float intensity) {
    PointLightCreateInfo create_info{};
    create_info.position  = position;
    create_info.color     = color;
    create_info.intensity = intensity;
    create_info.name      = "Editing Point Light";

    const entt::entity light_entity = scene.CreatePointLight(create_info);
    if (light_entity == entt::null) {
        LOG_ERROR(
            "SceneEditing AddPointLight failed: position=({}, {}, {}), color=({}, {}, {}), intensity={}",
            position.x,
            position.y,
            position.z,
            color.x,
            color.y,
            color.z,
            intensity
        );
        return false;
    }

    LOG_INFO(
        "SceneEditing AddPointLight created entity {}: position=({}, {}, {}), color=({}, {}, {}), "
        "intensity={}",
        static_cast<uint32>(entt::to_integral(light_entity)),
        position.x,
        position.y,
        position.z,
        color.x,
        color.y,
        color.z,
        intensity
    );
    return true;
}

} // namespace Moer::SceneEditing
