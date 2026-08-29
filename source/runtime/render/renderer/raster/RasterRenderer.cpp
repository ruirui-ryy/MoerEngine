#include "RasterRenderer.h"

#include "AaPass.h"
#include "AoPass.h"
#include "BilateralFilterDenoiserPass.h"
#include "BloomPass.h"
#include "CooperativeOpsPass.h"
#include "DirectionalShadowMaskPass.h"
#include "GeometryPass.h"
#include "HiZBuildPass.h"
#include "LightingPass.h"
#include "RasterResource.h"
#include "RasterTextures.h"
#include "RasterTool.h"
#include "RtaoDenoiserPass.h"
#include "ShadowDepthPass.h"
#include "SkyboxPass.h"
#include "SsrGroundTruthPass.h"
#include "SsrPass.h"
#include "TonemappingPass.h"
#include "config/ConfigManager.h"
#include "debug/RenderDocApi.h"
#include "misc/ScopedLogTimer.h"
#include "scene/LogicalComponents.h"
#include "scene/testcase/SceneTestCaseDispatcher.h"
#include "scene/testcase/SceneTestCaseRunner.h"
#include "taskgraph/TaskGraph.h"
#include "window/WindowContext.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <random>
#include <string_view>
#include <utility>

#include <stb/stb_image_write.h>

#if WITH_CUDA
#include "CudaPass.h"
#include "NeuralSsrTensorRTPass.h"
#include "TensorRTPass.h"
#endif

namespace Moer::Render::Raster {

namespace {

float GetElapsedTimeSeconds() {
    static const auto s_start_time = std::chrono::steady_clock::now();
    return std::chrono::duration<float>(std::chrono::steady_clock::now() - s_start_time).count();
}

uint64 MakeSsrSequenceId() {
    return static_cast<uint64>(std::chrono::duration_cast<std::chrono::milliseconds>(
                                   std::chrono::system_clock::now().time_since_epoch()
    )
                                   .count());
}

uint32 HashSsrSeed(uint32 value) {
    value ^= value >> 16u;
    value *= 0x7feb352du;
    value ^= value >> 15u;
    value *= 0x846ca68bu;
    value ^= value >> 16u;
    return value;
}

uint32 MakeSsrStochasticSeed(uint32 base_seed, uint64 frame_identity) {
    const uint32 folded_frame = static_cast<uint32>(frame_identity) ^
                                static_cast<uint32>(frame_identity >> 32u);
    const uint32 seed = HashSsrSeed(base_seed ^ HashSsrSeed(folded_frame + 0x9e3779b9u));
    // Zero is reserved in the shader for the ideal-specular compatibility path.
    return seed != 0u ? seed : 1u;
}

} // namespace

struct SsrExportTensor {
    std::string name;
    std::string channels_json;
    std::string dtype = "float16";
    Array<byte> data;
};

struct SsrCameraPose {
    Vector3f position;
    float    yaw;
    float    pitch;
    float    fov;
    float    aspect_ratio;
    float    near_clip;
    float    far_clip;
};

struct SsrMaterialRandomization {
    entt::entity entity                   = entt::null;
    float4       original_albedo_factor   = float4(1.0f);
    float4       randomized_albedo_factor = float4(1.0f);
};

struct SsrDatasetRandomization {
    bool                            enabled                = false;
    uint32                          seed                   = 0;
    uint                            variation_index        = 0;
    uint                            variation_count        = 1;
    float3                          camera_position_offset = float3(0.0f);
    float                           camera_yaw_offset      = 0.0f;
    float                           camera_pitch_offset    = 0.0f;
    float                           camera_fov_offset          = 0.0f;
    float                           ground_roughness_override = -1.0f;
    Array<SsrMaterialRandomization> materials;
};

struct SsrDatasetReadback {
    std::filesystem::path   output_directory;
    uint2                   resolution;
    uint64                  frame_index;
    uint                    ground_truth_spp;
    uint                    ground_truth_max_path_bounces;
    bool                    history_valid        = false;
    bool                    is_sequence_frame    = false;
    uint                    sequence_frame_index = 0;
    uint                    sequence_length      = 0;
    bool                    stochastic_glossy_enabled = false;
    bool                    hiz_traversal_enabled     = false;
    bool                    constant_incident_radiance_test = false;
    bool                    radiance_decomposition_test     = false;
    uint                    ao_mode                          = 0;
    float                   rtao_intensity                   = 0.0f;
    bool                    extra_ambient_enabled            = false;
    float                   extra_ambient_intensity          = 0.0f;
    uint                    shadow_map_mode                  = 0;
    bool                    pcss_enabled                     = false;
    bool                    debug_accumulation_enabled       = false;
    uint                    debug_accumulated_frames         = 0;
    uint32                  stochastic_seed           = 0;
    SsrCameraPose           camera_pose{};
    SsrDatasetRandomization randomization{};
    Array<SsrExportTensor>  tensors;
};

#if WITH_CUDA
struct SsrNeuralSnapshotReadback {
    std::filesystem::path output_directory;
    uint2                 resolution;
    uint2                 model_resolution;
    uint64                frame_index = 0;
    std::string           model_name;
    bool                  history_valid = false;
    bool                  ground_truth_available = false;
    float                 display_intensity = 1.0f;
    Array<byte>           model_input;
    Array<byte>           model_output;
    Array<byte>           scene_input;
    Array<byte>           noisy_ssr;
    Array<byte>           prediction;
    Array<byte>           lobe;
    Array<byte>           ground_truth;
};
#endif

namespace {

SsrCameraPose CaptureSsrCameraPose(const Camera& camera) {
    return {
        .position     = camera.GetPosition(),
        .yaw          = camera.GetYaw(),
        .pitch        = camera.GetPitch(),
        .fov          = camera.GetFov(),
        .aspect_ratio = camera.GetAspectRatio(),
        .near_clip    = camera.GetNearClip(),
        .far_clip     = camera.GetFarClip(),
    };
}

bool SsrCameraPosesNearlyEqual(const SsrCameraPose& lhs, const SsrCameraPose& rhs) {
    constexpr float position_epsilon = 1e-5f;
    constexpr float angle_epsilon    = 1e-4f;
    return std::abs(lhs.position.x - rhs.position.x) <= position_epsilon &&
           std::abs(lhs.position.y - rhs.position.y) <= position_epsilon &&
           std::abs(lhs.position.z - rhs.position.z) <= position_epsilon &&
           std::abs(lhs.yaw - rhs.yaw) <= angle_epsilon && std::abs(lhs.pitch - rhs.pitch) <= angle_epsilon &&
           std::abs(lhs.fov - rhs.fov) <= angle_epsilon;
}

void ApplySsrCameraPose(Camera& camera, const SsrCameraPose& pose) {
    camera.Initialize(
        pose.position, pose.yaw, pose.pitch, pose.fov, pose.aspect_ratio, pose.near_clip, pose.far_clip
    );
}

float RandomFloat(std::mt19937& rng, float minimum, float maximum) {
    return std::uniform_real_distribution<float>(minimum, maximum)(rng);
}

float3 HsvToRgb(float hue, float saturation, float value) {
    const float scaled_hue = hue * 6.0f;
    const int   sector     = static_cast<int>(std::floor(scaled_hue)) % 6;
    const float fraction   = scaled_hue - std::floor(scaled_hue);
    const float p          = value * (1.0f - saturation);
    const float q          = value * (1.0f - saturation * fraction);
    const float t          = value * (1.0f - saturation * (1.0f - fraction));
    switch (sector) {
        case 0:
            return float3(value, t, p);
        case 1:
            return float3(q, value, p);
        case 2:
            return float3(p, value, t);
        case 3:
            return float3(p, q, value);
        case 4:
            return float3(t, p, value);
        default:
            return float3(value, p, q);
    }
}

float SampleStratifiedRoughness(std::mt19937& rng, float minimum, float maximum) {
    const float range      = std::max(maximum - minimum, 0.0f);
    const float selector   = RandomFloat(rng, 0.0f, 1.0f);
    float       normalized = 0.0f;
    if (selector < 0.35f) {
        normalized = RandomFloat(rng, 0.0f, 0.25f);
    } else if (selector < 0.75f) {
        normalized = RandomFloat(rng, 0.25f, 0.625f);
    } else {
        normalized = RandomFloat(rng, 0.625f, 1.0f);
    }
    return minimum + normalized * range;
}

bool IsEligibleSsrRandomizationMaterial(const ecs::CMaterial& material) {
    constexpr float emissive_epsilon = 1e-6f;
    const float     emissive_energy  = material.emissive_factor.x * material.emissive_factor.x +
                                       material.emissive_factor.y * material.emissive_factor.y +
                                       material.emissive_factor.z * material.emissive_factor.z;
    return material.alpha_mode == EAlphaMode::Opaque && emissive_energy <= emissive_epsilon;
}

Array<SsrMaterialRandomization> CaptureSsrRandomizableMaterials(Scene& scene) {
    Array<SsrMaterialRandomization> snapshots;
    auto&                           registry = scene.r();
    snapshots.reserve(registry.view<const ecs::CMaterial>().size());
    registry.view<const ecs::CMaterial>().each([&](entt::entity entity, const ecs::CMaterial& material) {
        if (!IsEligibleSsrRandomizationMaterial(material)) {
            return;
        }
        snapshots.push_back({
            .entity                      = entity,
            .original_albedo_factor      = material.albedo_factor,
            .randomized_albedo_factor    = material.albedo_factor,
        });
    });
    return snapshots;
}

float GetSsrSceneDiagonal(const Scene& scene) {
    const entt::entity root = scene.GetRootNodeEntity();
    if (scene.IsValidNodeEntity(root)) {
        const auto& node = scene.GetNode(root);
        if (node.d_aabb.IsValid()) {
            return std::max(Lengthf(node.d_aabb.GetExtent()), 1.0f);
        }
    }
    return 1.0f;
}

SsrDatasetRandomization ApplySsrDatasetRandomization(
    Scene&                                 scene,
    const RasterConfig&                    config,
    const Array<SsrMaterialRandomization>& originals,
    uint                                   variation_index,
    uint                                   variation_count
) {
    SsrDatasetRandomization result;
    result.enabled         = config.ssr_dataset_randomization_enabled;
    result.seed            = static_cast<uint32>(config.ssr_dataset_random_seed) +
                             static_cast<uint32>(variation_index) * 0x9e3779b9u;
    result.variation_index = variation_index;
    result.variation_count = variation_count;
    result.materials       = originals;
    if (!result.enabled) {
        return result;
    }

    std::mt19937 rng(result.seed);
    const float  roughness_min = std::clamp(config.ssr_dataset_roughness_min, 0.0f, 1.0f);
    const float  roughness_max = std::clamp(config.ssr_dataset_roughness_max, roughness_min, 1.0f);
    if (config.ssr_dataset_randomize_roughness && config.ssr_is_force_ground_enable_ssr) {
        result.ground_roughness_override =
            SampleStratifiedRoughness(rng, roughness_min, roughness_max);
    }

    for (SsrMaterialRandomization& entry : result.materials) {
        if (config.ssr_dataset_randomize_base_color) {
            const float3 tint = HsvToRgb(
                RandomFloat(rng, 0.0f, 1.0f), RandomFloat(rng, 0.25f, 0.85f), RandomFloat(rng, 0.65f, 1.0f)
            );
            entry.randomized_albedo_factor = float4(tint.x, tint.y, tint.z, entry.original_albedo_factor.w);
        }
        if (config.ssr_dataset_randomize_base_color) {
            scene.Patch<ecs::CMaterial>(entry.entity, [&](ecs::CMaterial& material) {
                material.albedo_factor = entry.randomized_albedo_factor;
            });
        }
    }

    if (config.ssr_dataset_randomize_camera) {
        const float position_radius =
            GetSsrSceneDiagonal(scene) * std::clamp(config.ssr_dataset_camera_position_ratio, 0.0f, 0.1f);
        result.camera_position_offset = float3(
            RandomFloat(rng, -position_radius, position_radius),
            RandomFloat(rng, -position_radius, position_radius),
            RandomFloat(rng, -position_radius, position_radius)
        );
        result.camera_yaw_offset = RandomFloat(
            rng,
            -std::abs(config.ssr_dataset_camera_yaw_degrees),
            std::abs(config.ssr_dataset_camera_yaw_degrees)
        );
        result.camera_pitch_offset = RandomFloat(
            rng,
            -std::abs(config.ssr_dataset_camera_pitch_degrees),
            std::abs(config.ssr_dataset_camera_pitch_degrees)
        );
        result.camera_fov_offset = RandomFloat(
            rng,
            -std::abs(config.ssr_dataset_camera_fov_degrees),
            std::abs(config.ssr_dataset_camera_fov_degrees)
        );
    }
    return result;
}

Array<SsrCameraPose> ApplySsrCameraRandomization(
    const Array<SsrCameraPose>&    source,
    const SsrDatasetRandomization& randomization
) {
    Array<SsrCameraPose> result = source;
    if (!randomization.enabled) {
        return result;
    }
    for (SsrCameraPose& pose : result) {
        pose.position += randomization.camera_position_offset;
        pose.yaw += randomization.camera_yaw_offset;
        pose.pitch = std::clamp(pose.pitch + randomization.camera_pitch_offset, -89.0f, 89.0f);
        pose.fov   = std::clamp(pose.fov + randomization.camera_fov_offset, 20.0f, 100.0f);
    }
    return result;
}

void RestoreSsrDatasetMaterials(Scene& scene, const Array<SsrMaterialRandomization>& originals) {
    auto& registry = scene.r();
    for (const SsrMaterialRandomization& entry : originals) {
        if (!registry.valid(entry.entity) || !registry.all_of<ecs::CMaterial>(entry.entity)) {
            continue;
        }
        scene.Patch<ecs::CMaterial>(entry.entity, [&](ecs::CMaterial& material) {
            material.albedo_factor = entry.original_albedo_factor;
        });
    }
}

void EnqueueSsrTextureReadback(
    RasterContext&                       context,
    const SharedPtr<SsrDatasetReadback>& readback,
    std::string                          name,
    std::string                          channels_json,
    const TextureWithHandle&             texture,
    std::string                          dtype = "float16"
) {
    SsrExportTensor& tensor = readback->tensors.emplace_back();
    tensor.name             = std::move(name);
    tensor.channels_json    = std::move(channels_json);
    tensor.dtype            = std::move(dtype);
    tensor.data.resize(texture.tex->GetMipByteSize(0));
    context.cmd_list.CopyFrom(
        texture.tex->GetView(),
        std::span<byte>(tensor.data),
        std::format("Read Back SSR Dataset {}", tensor.name)
    );
}

#if WITH_CUDA
float DecodeFloat16(std::uint16_t value) {
    const std::uint32_t sign = static_cast<std::uint32_t>(value & 0x8000u) << 16u;
    std::uint32_t exponent = (value >> 10u) & 0x1fu;
    std::uint32_t mantissa = value & 0x03ffu;
    std::uint32_t bits = 0;
    if (exponent == 0u) {
        if (mantissa == 0u) {
            bits = sign;
        } else {
            exponent = 113u;
            while ((mantissa & 0x0400u) == 0u) {
                mantissa <<= 1u;
                --exponent;
            }
            mantissa &= 0x03ffu;
            bits = sign | (exponent << 23u) | (mantissa << 13u);
        }
    } else if (exponent == 31u) {
        bits = sign | 0x7f800000u | (mantissa << 13u);
    } else {
        bits = sign | ((exponent + 112u) << 23u) | (mantissa << 13u);
    }
    float result = 0.0f;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

unsigned char NeuralPreviewByte(std::uint16_t value) {
    const float decoded = DecodeFloat16(value);
    const float finite_value = std::isfinite(decoded) ? decoded : 0.0f;
    return static_cast<unsigned char>(
        std::lround(std::clamp(finite_value, 0.0f, 1.0f) * 255.0f)
    );
}

void QueueSsrNeuralSnapshotExport(
    RasterContext&          context,
    RasterConfig&           config,
    NeuralSsrTensorRTPass&  neural_pass,
    const TextureWithHandle& scene_input,
    uint64                  frame_index,
    bool                    neural_runtime_ready
) {
    if (!config.ssr_neural_snapshot_requested) {
        return;
    }
    config.ssr_neural_snapshot_requested = false;
    if (!neural_runtime_ready || !config.ssr_neural_history_valid) {
        config.ssr_neural_snapshot_status =
            "Snapshot skipped: wait until Neural SSR history is valid";
        return;
    }

    auto readback = MakeShared<SsrNeuralSnapshotReadback>();
    readback->resolution = context.GetResolution();
    readback->frame_index = frame_index;
    readback->model_name = config.ssr_neural_model == 1 ? "teacher" : "student";
    readback->history_valid = config.ssr_neural_history_valid;
    readback->ground_truth_available = config.ssr_gt_is_ready;
    readback->display_intensity = Max(config.ssr_display_intensity, 0.0f);
    readback->output_directory =
        ConfigManager::GetInstance().GetWorkspacePath()
        / "saved" / "ssr_neural_snapshots"
        / std::format("{}_{:06}", readback->model_name, frame_index);

    std::string tensor_copy_error;
    if (!neural_pass.CopyLastInferenceBuffers(
            readback->model_input,
            readback->model_output,
            readback->model_resolution,
            tensor_copy_error
        )) {
        config.ssr_neural_snapshot_status = std::format(
            "Snapshot skipped: {}", tensor_copy_error
        );
        return;
    }

    const TextureWithHandle& prediction = context.textures.ssr_neural_prediction;
    const TextureWithHandle& lobe = context.textures.ssr_lobe;
    const TextureWithHandle& noisy_ssr = context.textures.ssr_radiance;
    auto enqueue_texture = [&](const TextureWithHandle& texture, Array<byte>& bytes, std::string name) {
        bytes.resize(texture.tex->GetMipByteSize(0));
        context.cmd_list.CopyFrom(
            texture.tex->GetView(),
            std::span<byte>(bytes),
            std::move(name)
        );
    };
    enqueue_texture(scene_input, readback->scene_input, "Read Back Neural SSR Scene Input");
    enqueue_texture(noisy_ssr, readback->noisy_ssr, "Read Back Neural SSR 1spp Radiance");
    readback->prediction.resize(prediction.tex->GetMipByteSize(0));
    readback->lobe.resize(lobe.tex->GetMipByteSize(0));
    context.cmd_list.CopyFrom(
        prediction.tex->GetView(),
        std::span<byte>(readback->prediction),
        "Read Back Neural SSR Prediction"
    );
    context.cmd_list.CopyFrom(
        lobe.tex->GetView(),
        std::span<byte>(readback->lobe),
        "Read Back Neural SSR Lobe Mask"
    );
    if (readback->ground_truth_available) {
        enqueue_texture(
            context.textures.ssr_ground_truth,
            readback->ground_truth,
            "Read Back Neural SSR Ground Truth"
        );
    }

    context.cmd_list.AddCallback([readback]() {
        LambdaTask::Create([readback]() {
            std::error_code error;
            std::filesystem::create_directories(readback->output_directory, error);
            if (error) {
                LOG_ERROR(
                    "Failed to create Neural SSR snapshot directory '{}': {}",
                    readback->output_directory.generic_string(),
                    error.message()
                );
                return;
            }

            const size_t pixel_count =
                static_cast<size_t>(readback->resolution.x) * readback->resolution.y;
            const size_t expected_bytes = pixel_count * 4u * sizeof(std::uint16_t);
            const size_t model_pixel_count =
                static_cast<size_t>(readback->model_resolution.x)
                * readback->model_resolution.y;
            if (
                readback->scene_input.size() < expected_bytes
                || readback->noisy_ssr.size() < expected_bytes
                || readback->prediction.size() < expected_bytes
                || readback->lobe.size() < expected_bytes
                || readback->model_input.size()
                    != model_pixel_count * 15u * sizeof(std::uint16_t)
                || readback->model_output.size()
                    != model_pixel_count * 3u * sizeof(std::uint16_t)
                || (
                    readback->ground_truth_available
                    && readback->ground_truth.size() < expected_bytes
                )
            ) {
                LOG_ERROR("Neural SSR snapshot readback has an unexpected byte size.");
                return;
            }

            const auto* scene_half = reinterpret_cast<const std::uint16_t*>(
                readback->scene_input.data()
            );
            const auto* noisy_half = reinterpret_cast<const std::uint16_t*>(
                readback->noisy_ssr.data()
            );
            const auto* prediction_half = reinterpret_cast<const std::uint16_t*>(
                readback->prediction.data()
            );
            const auto* lobe_half = reinterpret_cast<const std::uint16_t*>(
                readback->lobe.data()
            );
            const auto* ground_truth_half = readback->ground_truth_available
                ? reinterpret_cast<const std::uint16_t*>(readback->ground_truth.data())
                : nullptr;
            Array<unsigned char> raw_rgb(pixel_count * 3u);
            Array<unsigned char> masked_rgb(pixel_count * 3u);
            Array<unsigned char> noisy_rgb(pixel_count * 3u);
            Array<unsigned char> composite_rgb(pixel_count * 3u);
            Array<unsigned char> ground_truth_rgb;
            if (readback->ground_truth_available) {
                ground_truth_rgb.resize(pixel_count * 3u);
            }
            Array<float> reflection_hdr(pixel_count * 4u);
            Array<float> composite_hdr(pixel_count * 4u);
            auto unit_byte = [](float value) {
                const float finite_value = std::isfinite(value) ? value : 0.0f;
                return static_cast<unsigned char>(
                    std::lround(std::clamp(finite_value, 0.0f, 1.0f) * 255.0f)
                );
            };
            auto reinhard = [](float value) {
                const float positive = std::isfinite(value) ? std::max(value, 0.0f) : 0.0f;
                return positive / (positive + 1.0f);
            };
            for (size_t pixel = 0; pixel < pixel_count; ++pixel) {
                bool reflective = false;
                for (size_t channel = 0; channel < 4u; ++channel) {
                    const float lobe_value = DecodeFloat16(lobe_half[pixel * 4u + channel]);
                    reflective |= std::isfinite(lobe_value) && std::abs(lobe_value) > 1e-6f;
                }
                for (size_t channel = 0; channel < 3u; ++channel) {
                    const float prediction_ldr = std::clamp(
                        DecodeFloat16(prediction_half[pixel * 4u + channel]),
                        0.0f,
                        1.0f
                    );
                    const unsigned char value = unit_byte(prediction_ldr);
                    raw_rgb[pixel * 3u + channel] = value;
                    masked_rgb[pixel * 3u + channel] = reflective ? value : 0u;
                    const float noisy_hdr =
                        DecodeFloat16(noisy_half[pixel * 4u + channel]);
                    const bool noisy_valid =
                        DecodeFloat16(noisy_half[pixel * 4u + 3u]) > 0.5f;
                    noisy_rgb[pixel * 3u + channel] = unit_byte(
                        noisy_valid ? reinhard(noisy_hdr) : 0.0f
                    );
                    const float inverse_denominator = std::max(
                        1.0f - prediction_ldr,
                        1e-3f
                    );
                    const float decoded_reflection = reflective
                        ? prediction_ldr / inverse_denominator
                        : 0.0f;
                    const float scene = std::max(
                        DecodeFloat16(scene_half[pixel * 4u + channel]),
                        0.0f
                    );
                    const float composite = std::min(
                        scene + decoded_reflection * readback->display_intensity,
                        65000.0f
                    );
                    reflection_hdr[pixel * 4u + channel] = decoded_reflection;
                    composite_hdr[pixel * 4u + channel] = composite;
                    composite_rgb[pixel * 3u + channel] = unit_byte(reinhard(composite));
                    if (ground_truth_half != nullptr) {
                        const bool target_valid =
                            DecodeFloat16(ground_truth_half[pixel * 4u + 3u]) > 0.5f;
                        const float target = DecodeFloat16(
                            ground_truth_half[pixel * 4u + channel]
                        );
                        ground_truth_rgb[pixel * 3u + channel] = unit_byte(
                            target_valid ? reinhard(target) : 0.0f
                        );
                    }
                }
                reflection_hdr[pixel * 4u + 3u] = reflective ? 1.0f : 0.0f;
                composite_hdr[pixel * 4u + 3u] = 1.0f;
            }

            auto write_png = [&](const char* name, const Array<unsigned char>& rgb) {
                const auto path = readback->output_directory / name;
                stbi_write_png(
                    path.string().c_str(),
                    static_cast<int>(readback->resolution.x),
                    static_cast<int>(readback->resolution.y),
                    3,
                    rgb.data(),
                    static_cast<int>(readback->resolution.x * 3u)
                );
            };
            write_png("prediction_raw.png", raw_rgb);
            write_png("prediction_masked.png", masked_rgb);
            write_png("noisy_ssr_reinhard.png", noisy_rgb);
            write_png("neural_composite_reinhard.png", composite_rgb);
            if (readback->ground_truth_available) {
                write_png("ground_truth_reinhard.png", ground_truth_rgb);
            }

            auto write_bytes = [&](const char* name, const void* data, size_t size) {
                std::ofstream binary(readback->output_directory / name, std::ios::binary);
                binary.write(
                    reinterpret_cast<const char*>(data),
                    static_cast<std::streamsize>(size)
                );
            };
            write_bytes(
                "model_input_nchw16f.bin",
                readback->model_input.data(),
                readback->model_input.size()
            );
            write_bytes(
                "model_output_nchw16f.bin",
                readback->model_output.data(),
                readback->model_output.size()
            );
            write_bytes(
                "scene_input_rgba16f.bin",
                readback->scene_input.data(),
                readback->scene_input.size()
            );
            write_bytes(
                "noisy_ssr_rgba16f.bin",
                readback->noisy_ssr.data(),
                readback->noisy_ssr.size()
            );
            write_bytes(
                "prediction_rgba16f.bin",
                readback->prediction.data(),
                readback->prediction.size()
            );
            write_bytes(
                "teacher_reflection_hdr_rgba32f.bin",
                reflection_hdr.data(),
                reflection_hdr.size() * sizeof(float)
            );
            write_bytes(
                "neural_composite_hdr_rgba32f.bin",
                composite_hdr.data(),
                composite_hdr.size() * sizeof(float)
            );
            if (readback->ground_truth_available) {
                write_bytes(
                    "ground_truth_rgba16f.bin",
                    readback->ground_truth.data(),
                    readback->ground_truth.size()
                );
            }

            static constexpr const char* channel_names[15] = {
                "noisy_ssr_r", "noisy_ssr_g", "noisy_ssr_b",
                "lobe_major_radius", "lobe_minor_radius",
                "lobe_major_direction_x", "lobe_major_direction_y",
                "edge_factor", "normalized_hit_distance",
                "glossy_history_r", "glossy_history_g", "glossy_history_b",
                "geometry_history_r", "geometry_history_g", "geometry_history_b",
            };
            const auto* model_input_half = reinterpret_cast<const std::uint16_t*>(
                readback->model_input.data()
            );

            std::ofstream metadata(readback->output_directory / "metadata.json");
            metadata << "{\n"
                     << "  \"model\": \"" << readback->model_name << "\",\n"
                     << "  \"frame_index\": " << readback->frame_index << ",\n"
                     << "  \"width\": " << readback->resolution.x << ",\n"
                     << "  \"height\": " << readback->resolution.y << ",\n"
                     << "  \"model_width\": " << readback->model_resolution.x << ",\n"
                     << "  \"model_height\": " << readback->model_resolution.y << ",\n"
                     << "  \"history_valid\": "
                     << (readback->history_valid ? "true" : "false") << ",\n"
                     << "  \"ground_truth_available\": "
                     << (readback->ground_truth_available ? "true" : "false") << ",\n"
                     << "  \"display_intensity\": " << readback->display_intensity << ",\n"
                     << "  \"layout\": \"HWC RGBA\",\n"
                     << "  \"dtype\": \"float16\",\n"
                     << "  \"color_space\": \"reinhard_ldr\",\n"
                     << "  \"preview_contract\": \"clamp(prediction,0,1)*255\",\n"
                     << "  \"model_input_layout\": \"NCHW float16\",\n"
                     << "  \"model_input_channels\": [\n";
            for (size_t channel = 0; channel < 15u; ++channel) {
                float minimum = std::numeric_limits<float>::infinity();
                float maximum = -std::numeric_limits<float>::infinity();
                double sum = 0.0;
                for (size_t pixel = 0; pixel < model_pixel_count; ++pixel) {
                    const float value = DecodeFloat16(
                        model_input_half[channel * model_pixel_count + pixel]
                    );
                    const float finite_value = std::isfinite(value) ? value : 0.0f;
                    minimum = std::min(minimum, finite_value);
                    maximum = std::max(maximum, finite_value);
                    sum += finite_value;
                }
                metadata << "    {\"name\": \"" << channel_names[channel]
                         << "\", \"minimum\": " << minimum
                         << ", \"maximum\": " << maximum
                         << ", \"mean\": " << (sum / model_pixel_count) << "}"
                         << (channel + 1u < 15u ? "," : "") << "\n";
            }
            metadata << "  ],\n"
                     << "  \"note\": \"Prediction is bilinearly upscaled from the ONNX model resolution; HDR binaries use HWC RGBA float32\"\n"
                     << "}\n";
            LOG_INFO(
                "Exported Neural SSR snapshot to '{}'.",
                readback->output_directory.generic_string()
            );
        }).Dispatch();
    });

    config.ssr_neural_snapshot_status = std::format(
        "Queued snapshot: saved/ssr_neural_snapshots/{}_{:06}",
        readback->model_name,
        frame_index
    );
}
#endif

void EnqueueSsrInputReadbacks(RasterContext& context, const SharedPtr<SsrDatasetReadback>& readback) {
    EnqueueSsrTextureReadback(
        context,
        readback,
        "ssr_radiance",
        R"(["indirect_specular_sample_r","indirect_specular_sample_g","indirect_specular_sample_b","hit_mask"])",
        context.textures.ssr_radiance
    );
    EnqueueSsrTextureReadback(
        context,
        readback,
        "ssr_hit_data",
        R"(["hit_uv_x","hit_uv_y","normalized_hit_distance","edge_factor"])",
        context.textures.ssr_hit_data
    );
    EnqueueSsrTextureReadback(
        context,
        readback,
        "ssr_lobe",
        R"(["major_radius","minor_radius","major_direction_x","major_direction_y"])",
        context.textures.ssr_lobe
    );
    EnqueueSsrTextureReadback(
        context,
        readback,
        "ssr_history_glossy",
        R"(["history_r","history_g","history_b","warp_valid"])",
        context.textures.ssr_history_glossy
    );
    EnqueueSsrTextureReadback(
        context,
        readback,
        "ssr_history_geometry",
        R"(["history_r","history_g","history_b","warp_valid"])",
        context.textures.ssr_history_geometry
    );
    EnqueueSsrTextureReadback(
        context,
        readback,
        "ssr_reprojection_glossy",
        R"(["previous_uv_x","previous_uv_y","warp_valid","reserved"])",
        context.textures.ssr_reprojection_glossy
    );
    EnqueueSsrTextureReadback(
        context,
        readback,
        "ssr_reprojection_geometry",
        R"(["previous_uv_x","previous_uv_y","warp_valid","reserved"])",
        context.textures.ssr_reprojection_geometry
    );
}

void EnqueueSsrGroundTruthReadback(RasterContext& context, const SharedPtr<SsrDatasetReadback>& readback) {
    EnqueueSsrTextureReadback(
        context,
        readback,
        "ssr_ground_truth",
        R"(["indirect_specular_r","indirect_specular_g","indirect_specular_b","reflection_mask"])",
        context.textures.ssr_ground_truth
    );
}

void EnqueueSsrRadianceDecompositionInputReadbacks(
    RasterContext& context,
    const SharedPtr<SsrDatasetReadback>& readback
) {
    if (!readback->radiance_decomposition_test) {
        return;
    }
    EnqueueSsrTextureReadback(
        context,
        readback,
        "ssr_incident_radiance",
        R"(["incident_r","incident_g","incident_b","hit_mask"])",
        context.textures.ssr_diagnostic_incident
    );
    EnqueueSsrTextureReadback(
        context,
        readback,
        "ssr_primary_sample_weight",
        R"(["weight_r","weight_g","weight_b","valid"])",
        context.textures.ssr_diagnostic_primary_weight
    );
    EnqueueSsrTextureReadback(
        context,
        readback,
        "ssr_hit_direct_diagnostic",
        R"(["camera_view_unshadowed_direct_luminance","ray_view_unshadowed_direct_luminance","ray_view_rt_visible_direct_luminance","valid"])",
        context.textures.ssr_diagnostic_hit_direct
    );
    EnqueueSsrTextureReadback(
        context,
        readback,
        "ssr_primary_rt_diagnostic",
        R"(["rt_hit_mask","rt_to_ssr_hit_distance_ratio","screen_hit_relative_perpendicular_error","screen_hit_forward"])",
        context.textures.ssr_diagnostic_primary_rt
    );
    EnqueueSsrTextureReadback(
        context,
        readback,
        "raster_lighting_shadowed_pre_ao",
        R"(["radiance_r","radiance_g","radiance_b","alpha"])",
        context.textures.lighting_output
    );
    EnqueueSsrTextureReadback(
        context,
        readback,
        "raster_lighting_unshadowed_pre_ao",
        R"(["radiance_r","radiance_g","radiance_b","alpha"])",
        context.textures.ssr_raster_unshadowed
    );
    if (readback->debug_accumulation_enabled && readback->debug_accumulated_frames > 0) {
        EnqueueSsrTextureReadback(
            context,
            readback,
            "ssr_long_term_accumulation",
            R"(["mean_r","mean_g","mean_b","mean_hit_probability"])",
            context.textures.ssr_debug_accumulation,
            "float32"
        );
    }
}

void EnqueueSsrRadianceDecompositionGroundTruthReadback(
    RasterContext& context,
    const SharedPtr<SsrDatasetReadback>& readback
) {
    if (!readback->radiance_decomposition_test) {
        return;
    }
    EnqueueSsrTextureReadback(
        context,
        readback,
        "gt_environment_accumulation",
        R"(["weighted_sum_r","weighted_sum_g","weighted_sum_b","environment_path_count"])",
        context.textures.ssr_gt_environment_accumulation,
        "float32"
    );
}

void ScheduleSsrDatasetWrite(RasterContext& context, const SharedPtr<SsrDatasetReadback>& readback) {
    context.cmd_list.AddCallback([readback]() {
        LambdaTask::Create([readback]() {
            std::error_code error;
            std::filesystem::create_directories(readback->output_directory, error);
            if (error) {
                LOG_ERROR(
                    "Failed to create SSR dataset directory '{}': {}",
                    readback->output_directory.generic_string(),
                    error.message()
                );
                return;
            }

            for (const SsrExportTensor& tensor : readback->tensors) {
                std::ofstream output(readback->output_directory / (tensor.name + ".bin"), std::ios::binary);
                if (!output) {
                    LOG_ERROR("Failed to export SSR tensor '{}'.", tensor.name);
                    return;
                }
                output.write(
                    reinterpret_cast<const char*>(tensor.data.data()),
                    static_cast<std::streamsize>(tensor.data.size())
                );
            }

            std::ofstream metadata(readback->output_directory / "metadata.json");
            if (!metadata) {
                LOG_ERROR("Failed to export SSR dataset metadata.");
                return;
            }

            metadata << "{\n"
                     << "  \"width\": " << readback->resolution.x << ",\n"
                     << "  \"height\": " << readback->resolution.y << ",\n"
                     << "  \"frame_index\": " << readback->frame_index << ",\n"
                     << "  \"history_valid\": " << (readback->history_valid ? "true" : "false") << ",\n";
            if (readback->is_sequence_frame) {
                metadata << "  \"sequence_frame_index\": " << readback->sequence_frame_index << ",\n"
                         << "  \"sequence_length\": " << readback->sequence_length << ",\n"
                         << "  \"camera\": {\n"
                         << "    \"position\": [" << readback->camera_pose.position.x << ", "
                         << readback->camera_pose.position.y << ", " << readback->camera_pose.position.z
                         << "],\n"
                         << "    \"yaw\": " << readback->camera_pose.yaw << ",\n"
                         << "    \"pitch\": " << readback->camera_pose.pitch << ",\n"
                         << "    \"fov\": " << readback->camera_pose.fov << ",\n"
                         << "    \"aspect_ratio\": " << readback->camera_pose.aspect_ratio << ",\n"
                         << "    \"near_clip\": " << readback->camera_pose.near_clip << ",\n"
                         << "    \"far_clip\": " << readback->camera_pose.far_clip << "\n"
                         << "  },\n"
                         << "  \"randomization\": {\n"
                         << "    \"enabled\": " << (readback->randomization.enabled ? "true" : "false")
                         << ",\n"
                         << "    \"seed\": " << readback->randomization.seed << ",\n"
                         << "    \"variation_index\": " << readback->randomization.variation_index << ",\n"
                         << "    \"variation_count\": " << readback->randomization.variation_count << ",\n"
                         << "    \"ground_roughness_override\": "
                         << readback->randomization.ground_roughness_override << "\n"
                         << "  },\n";
            }
            metadata << "  \"layout\": \"HWC\",\n"
                     << "  \"ssr_generator\": \""
                     << (readback->stochastic_glossy_enabled ? "ggx_vndf_stochastic_1spp" : "ideal_specular")
                     << "\",\n"
                     << "  \"ssr_rays_per_pixel\": 1,\n"
                     << "  \"ssr_importance_sampling\": \""
                     << (readback->stochastic_glossy_enabled ? "ggx_vndf" : "none") << "\",\n"
                     << "  \"ssr_delta_roughness_threshold\": 0.01,\n"
                     << "  \"ssr_radiance_contract\": \"primary_indirect_specular_contribution\",\n"
                     << "  \"ssr_incident_radiance_source\": \""
                     << (readback->constant_incident_radiance_test
                             ? "diagnostic_constant_white"
                             : "screen_color_at_hit")
                     << "\",\n"
                     << "  \"diagnostic_constant_incident_radiance\": "
                     << (readback->constant_incident_radiance_test ? "true" : "false") << ",\n"
                     << "  \"diagnostic_radiance_decomposition\": "
                     << (readback->radiance_decomposition_test ? "true" : "false") << ",\n"
                     << "  \"radiance_decomposition_contract\": \""
                     << (readback->radiance_decomposition_test
                             ? "ssr_radiance_decomposition_v4"
                             : "none")
                     << "\",\n"
                     << "  \"radiance_decomposition_state\": {\n"
                     << "    \"screen_color_stage\": \"post_ao_post_optional_bilateral_linear_hdr\",\n"
                     << "    \"ao_mode\": " << readback->ao_mode << ",\n"
                     << "    \"rtao_intensity\": " << readback->rtao_intensity << ",\n"
                     << "    \"extra_ambient_enabled\": "
                     << (readback->extra_ambient_enabled ? "true" : "false") << ",\n"
                     << "    \"extra_ambient_intensity\": "
                     << readback->extra_ambient_intensity << ",\n"
                     << "    \"shadow_map_mode\": " << readback->shadow_map_mode << ",\n"
                     << "    \"pcss_enabled\": "
                     << (readback->pcss_enabled ? "true" : "false") << ",\n"
                     << "    \"debug_accumulation_enabled\": "
                     << (readback->debug_accumulation_enabled ? "true" : "false") << ",\n"
                     << "    \"debug_accumulated_frames\": "
                     << readback->debug_accumulated_frames << "\n"
                     << "  },\n"
                     << "  \"raster_direct_lighting_contract\": "
                        "\"gt_aligned_diffuse_specular\",\n"
                     << "  \"ssr_traversal\": \""
                     << (readback->hiz_traversal_enabled
                             ? "reverse_z_hiz_nearest_with_linear_fallback"
                             : "linear_march")
                     << "\",\n"
                     << "  \"stochastic_seed\": " << readback->stochastic_seed << ",\n"
                     << "  \"dtype\": \"float16\",\n"
                     << "  \"endianness\": \"little\",\n"
                     << "  \"color_space\": \"linear_hdr\",\n"
                     << "  \"history_source\": \"previous_primary_indirect_specular_contribution\",\n"
                     << "  \"ground_truth_included\": true,\n"
                     << "  \"ground_truth_generator\": \"multi_bounce_nee_path_traced_specular_reference\",\n"
                     << "  \"ground_truth_instance_transform_contract\": "
                        "\"vulkan_row_major_object_to_world_v1\",\n"
                     << "  \"ground_truth_material_contract\": "
                        "\"raster_aligned_bc5_orm_v1\",\n"
                     << "  \"ground_truth_spp\": " << readback->ground_truth_spp << ",\n"
                     << "  \"ground_truth_max_path_bounces\": "
                     << readback->ground_truth_max_path_bounces << ",\n"
                     << "  \"ground_truth_component\": \"indirect_specular\",\n"
                     << "  \"ground_truth_denoiser\": \"none\",\n"
                     << "  \"ground_truth_complete\": true,\n"
                     << "  \"ground_truth_paper_equivalent\": false,\n"
                     << "  \"ground_truth_limitations\": "
                        "\"opaque geometry, static cubemap environment, no OptiX denoising\",\n"
                     << "  \"tone_mapping\": \"none\",\n"
                     << "  \"tensors\": [\n";
            for (size_t i = 0; i < readback->tensors.size(); i++) {
                const SsrExportTensor& tensor = readback->tensors[i];
                metadata << "    {\"name\":\"" << tensor.name << "\",\"file\":\"" << tensor.name
                         << ".bin\",\"channels\":" << tensor.channels_json
                         << ",\"dtype\":\"" << tensor.dtype << "\"}";
                metadata << (i + 1 < readback->tensors.size() ? ",\n" : "\n");
            }
            metadata << "  ]\n}\n";

            LOG_INFO("Exported SSR training frame to '{}'.", readback->output_directory.generic_string());
        }).Dispatch();
    });
}

void QueueSsrDatasetExport(
    RasterContext& context,
    RasterConfig&  config,
    uint64         frame_index,
    bool           temporal_output_valid,
    uint32         stochastic_seed
) {
    if (!config.ssr_export_requested || !temporal_output_valid || !config.ssr_gt_is_ready) {
        return;
    }
    config.ssr_export_requested = false;

    auto readback              = MakeShared<SsrDatasetReadback>();
    readback->resolution       = context.GetResolution();
    readback->frame_index      = frame_index;
    readback->ground_truth_spp = config.ssr_gt_accumulated_spp;
    readback->ground_truth_max_path_bounces =
        static_cast<uint>(std::max(config.ssr_gt_max_path_bounces, 1));
    readback->history_valid    = temporal_output_valid;
    readback->stochastic_glossy_enabled = config.ssr_is_stochastic_glossy_enabled;
    readback->hiz_traversal_enabled     = config.ssr_is_hiz_enabled;
    readback->constant_incident_radiance_test =
        config.ssr_constant_incident_radiance_test;
    readback->radiance_decomposition_test =
        config.ssr_radiance_decomposition_test;
    readback->ao_mode = static_cast<uint>(config.ao_mode);
    readback->rtao_intensity = config.rtao_intensity;
    readback->extra_ambient_enabled = config.shading_enable_extra_ambient;
    readback->extra_ambient_intensity = config.shading_extra_ambient_intensity;
    readback->shadow_map_mode = static_cast<uint>(config.shadow_map_mode);
    readback->pcss_enabled = config.shadow_pcss_enabled;
    readback->debug_accumulation_enabled = config.ssr_is_debug_accumulation_enabled;
    readback->debug_accumulated_frames = config.ssr_debug_accumulated_frames;
    readback->stochastic_seed           = stochastic_seed;
    readback->output_directory = ConfigManager::GetInstance().GetWorkspacePath() / "saved" / "ssr_dataset" /
                                 std::format("frame_{:06}", frame_index);
    readback->tensors.reserve(readback->radiance_decomposition_test ? 16 : 8);

    EnqueueSsrInputReadbacks(context, readback);
    EnqueueSsrRadianceDecompositionInputReadbacks(context, readback);
    EnqueueSsrGroundTruthReadback(context, readback);
    EnqueueSsrRadianceDecompositionGroundTruthReadback(context, readback);
    ScheduleSsrDatasetWrite(context, readback);
}

void ScheduleSsrSequenceManifestWrite(
    RasterContext&          context,
    std::filesystem::path   output_directory,
    Array<SsrCameraPose>    poses,
    uint                    ground_truth_spp,
    uint                    ground_truth_max_path_bounces,
    uint                    recording_stride,
    bool                    stochastic_glossy_enabled,
    bool                    hiz_traversal_enabled,
    bool                    constant_incident_radiance_test,
    bool                    radiance_decomposition_test,
    uint32                  stochastic_seed_base,
    SsrDatasetRandomization randomization
) {
    context.cmd_list.AddCallback([output_directory = std::move(output_directory),
                                  poses            = std::move(poses),
                                  ground_truth_spp,
                                  ground_truth_max_path_bounces,
                                  recording_stride,
                                  stochastic_glossy_enabled,
                                  hiz_traversal_enabled,
                                  constant_incident_radiance_test,
                                  radiance_decomposition_test,
                                  stochastic_seed_base,
                                  randomization = std::move(randomization)]() {
        LambdaTask::Create([
            output_directory,
            poses,
            ground_truth_spp,
            ground_truth_max_path_bounces,
            recording_stride,
            stochastic_glossy_enabled,
            hiz_traversal_enabled,
            constant_incident_radiance_test,
            radiance_decomposition_test,
            stochastic_seed_base,
            randomization
        ]() {
            std::error_code error;
            std::filesystem::create_directories(output_directory, error);
            if (error) {
                LOG_ERROR(
                    "Failed to create SSR sequence directory '{}': {}",
                    output_directory.generic_string(),
                    error.message()
                );
                return;
            }

            std::ofstream manifest(output_directory / "sequence.json");
            if (!manifest) {
                LOG_ERROR("Failed to export SSR sequence manifest.");
                return;
            }

            manifest << "{\n"
                     << "  \"format\": \"moer_ssr_sequence_v1\",\n"
                     << "  \"frame_count\": " << poses.size() << ",\n"
                     << "  \"recording_stride\": " << recording_stride << ",\n"
                     << "  \"ground_truth_spp\": " << ground_truth_spp << ",\n"
                     << "  \"ground_truth_max_path_bounces\": "
                     << ground_truth_max_path_bounces << ",\n"
                     << "  \"first_frame_history_valid\": false,\n"
                     << "  \"ssr_generator\": \""
                     << (stochastic_glossy_enabled ? "ggx_vndf_stochastic_1spp" : "ideal_specular")
                     << "\",\n"
                     << "  \"ssr_rays_per_pixel\": 1,\n"
                     << "  \"ssr_importance_sampling\": \""
                     << (stochastic_glossy_enabled ? "ggx_vndf" : "none") << "\",\n"
                     << "  \"ssr_delta_roughness_threshold\": 0.01,\n"
                     << "  \"ssr_radiance_contract\": \"primary_indirect_specular_contribution\",\n"
                     << "  \"ssr_incident_radiance_source\": \""
                     << (constant_incident_radiance_test
                             ? "diagnostic_constant_white"
                             : "screen_color_at_hit")
                     << "\",\n"
                     << "  \"diagnostic_constant_incident_radiance\": "
                     << (constant_incident_radiance_test ? "true" : "false") << ",\n"
                     << "  \"diagnostic_radiance_decomposition\": "
                     << (radiance_decomposition_test ? "true" : "false") << ",\n"
                     << "  \"radiance_decomposition_contract\": \""
                     << (radiance_decomposition_test
                             ? "ssr_radiance_decomposition_v4"
                             : "none")
                     << "\",\n"
                     << "  \"raster_direct_lighting_contract\": "
                        "\"gt_aligned_diffuse_specular\",\n"
                     << "  \"ground_truth_instance_transform_contract\": "
                        "\"vulkan_row_major_object_to_world_v1\",\n"
                     << "  \"ground_truth_material_contract\": "
                        "\"raster_aligned_bc5_orm_v1\",\n"
                     << "  \"ssr_traversal\": \""
                     << (hiz_traversal_enabled
                             ? "reverse_z_hiz_nearest_with_linear_fallback"
                             : "linear_march")
                     << "\",\n"
                     << "  \"stochastic_seed_base\": " << stochastic_seed_base << ",\n"
                     << "  \"stochastic_seed_derivation\": "
                        "\"hash(base_seed xor hash(randomization_seed), sequence_frame_index)\",\n"
                     << "  \"randomization\": {\n"
                     << "    \"enabled\": " << (randomization.enabled ? "true" : "false") << ",\n"
                     << "    \"seed\": " << randomization.seed << ",\n"
                     << "    \"variation_index\": " << randomization.variation_index << ",\n"
                     << "    \"variation_count\": " << randomization.variation_count << ",\n"
                     << "    \"camera_position_offset\": [" << randomization.camera_position_offset.x << ","
                     << randomization.camera_position_offset.y << ","
                     << randomization.camera_position_offset.z << "],\n"
                     << "    \"camera_yaw_offset\": " << randomization.camera_yaw_offset << ",\n"
                     << "    \"camera_pitch_offset\": " << randomization.camera_pitch_offset << ",\n"
                     << "    \"camera_fov_offset\": " << randomization.camera_fov_offset << ",\n"
                     << "    \"ground_roughness_override\": "
                     << randomization.ground_roughness_override << ",\n"
                     << "    \"materials\": [\n";
            for (size_t i = 0; i < randomization.materials.size(); ++i) {
                const auto& material = randomization.materials[i];
                manifest << "      {\"entity\":" << entt::to_integral(material.entity)
                         << ",\"original_base_color\":[" << material.original_albedo_factor.x << ","
                         << material.original_albedo_factor.y << "," << material.original_albedo_factor.z
                         << "," << material.original_albedo_factor.w << "]"
                         << ",\"randomized_base_color\":[" << material.randomized_albedo_factor.x << ","
                         << material.randomized_albedo_factor.y << "," << material.randomized_albedo_factor.z
                         << "," << material.randomized_albedo_factor.w << "]}";
                manifest << (i + 1 < randomization.materials.size() ? ",\n" : "\n");
            }
            manifest << "    ]\n"
                     << "  },\n"
                     << "  \"frames\": [\n";
            for (size_t i = 0; i < poses.size(); ++i) {
                const auto& pose = poses[i];
                manifest << "    {\"index\":" << i << ",\"directory\":\"" << std::format("frame_{:04}", i)
                         << "\",\"position\":[" << pose.position.x << "," << pose.position.y << ","
                         << pose.position.z << "],\"yaw\":" << pose.yaw << ",\"pitch\":" << pose.pitch << "}";
                manifest << (i + 1 < poses.size() ? ",\n" : "\n");
            }
            manifest << "  ]\n}\n";

            LOG_INFO(
                "Exported SSR sequence manifest to '{}'.",
                (output_directory / "sequence.json").generic_string()
            );
        }).Dispatch();
    });
}

} // namespace

class SsrSequenceCaptureState {
public:
    enum class Phase {
        IDLE,
        RECORDING,
        APPLY_RANDOMIZATION,
        WAIT_RANDOMIZATION_UPLOAD,
        APPLY_POSE,
        ACCUMULATING_GT,
        RESTORE_MATERIALS,
        WAIT_MATERIAL_RESTORE,
        RESTORE_CAMERA,
    };

    Phase                           phase = Phase::IDLE;
    Array<SsrCameraPose>            poses;
    Array<SsrCameraPose>            recorded_poses;
    SsrCameraPose                   recording_anchor{};
    bool                            recording_started     = false;
    uint                            record_stride_counter = 0;
    uint                            capture_index         = 0;
    std::filesystem::path           output_directory;
    SsrCameraPose                   original_camera{};
    float                           original_ground_roughness_override = -1.0f;
    Array<SsrMaterialRandomization> original_materials;
    SsrDatasetRandomization         active_randomization{};
    uint                            variation_index = 0;
    uint                            variation_count = 1;
    SharedPtr<SsrDatasetReadback>   current_readback;
};

RasterRenderer::RasterRenderer(
    uint2&                        _resolution,
    const SharedPtr<EditorConfig> _config,
    const EngineHooks&            _hooks
) :
    // Super
    Renderer(_resolution, _config, _hooks) {
    ScopedLogTimer startup_timer("[Startup][RasterRenderer] RasterRenderer::Constructor() total");

    raster_context_ptr =
        MakeUnique<RasterContext>(device, manager, gfx_queue, bindless_array, cmd_list, scene, resolution);
    auto& raster_context = *raster_context_ptr;

    raster_context.CreateFrameBuffers();
    raster_context.UploadExternalFrameBuffers();
    raster_context.AllocateFrameBuffers();

    gfx_queue.Execute(cmd_list.Submit());
    gfx_queue.Sync();

    hiz_build_pass               = MakeUnique<HiZBuildPass>(raster_context);
    shadow_depth_pass            = MakeUnique<ShadowDepthPass>(raster_context);
    directional_shadow_mask_pass = MakeUnique<DirectionalShadowMaskPass>(raster_context);
    geometry_pass                = MakeUnique<GeometryPass>(raster_context);
    lighting_pass                = MakeUnique<LightingPass>(raster_context);
    skybox_pass                  = MakeUnique<SkyboxPass>(raster_context);
    ao_pass                      = MakeUnique<AoPass>(raster_context);
    rtao_denoiser_pass           = MakeUnique<RtaoDenoiserPass>(raster_context);
    bfd_pass                     = MakeUnique<BilateralFilterDenoiserPass>(raster_context);
    ssr_pass                     = MakeUnique<SsrPass>(raster_context);
    ssr_ground_truth_pass        = MakeUnique<SsrGroundTruthPass>(raster_context);
    ssr_sequence_capture         = MakeUnique<SsrSequenceCaptureState>();
    cooperative_ops_pass         = MakeUnique<CooperativeOpsPass>(raster_context);
    aa_pass                      = MakeUnique<AaPass>(raster_context);
    bloom_pass                   = MakeUnique<BloomPass>(raster_context);
    tonemapping_pass             = MakeUnique<TonemappingPass>(raster_context);

#if WITH_CUDA
    // 固定CudaPass位于AoPass之后（需要保证AoPass必定往 ao_output 中写入数据
    cuda_pass      = MakeUnique<CudaPass>(raster_context, raster_context.textures.ao_output.tex);
    tensor_rt_pass = MakeUnique<TensorRTPass>(
        raster_context,
        raster_context.textures.ao_output_ambient_only.tex,
        raster_context.textures.depth_linear_sampler.tex->CastToTextureRef(),
        // 下面这个color，需要传入lighting_output，而非ao_output，因为模型的输入需要不带ao的color
        raster_context.textures.lighting_output.tex,
        raster_context.textures.camera_motion_vector.tex,
        raster_context.textures.ao_output_ambient_only_1.tex
    );
    neural_ssr_tensor_rt_pass = MakeUnique<NeuralSsrTensorRTPass>(raster_context);
#endif

    cmd_list.UpdateBindlessArray(bindless_array);
    gfx_queue.Execute(cmd_list.Submit());
    gfx_queue.Sync();

    // Other vars

    LOG_INFO(
        "Cooperative Matrix & Vector Extensions is Enabled: {}",
        device.IsExtensionCooperativeEnabled() ? "Yes" : "No"
    );
}

RasterRenderer::~RasterRenderer() {
    auto& raster_context = *raster_context_ptr;
#if WITH_CUDA
    neural_ssr_tensor_rt_pass.reset();
    tensor_rt_pass.reset();
    cuda_pass.reset();
#endif
    raster_context.FreeFrameBuffers(true);

    // 下面这段需要在Renderer子类中执行。否则各种Pass对象被Release的时候，对应的资源还没有被释放
    ReleaseResources();
}

void RasterRenderer::Run(const SharedPtr<EditorConfig> editor_config, const EngineHooks& hooks) {
    while (WindowContext::ShouldClose(WindowContext::GetMainWindow()) == false) {
        if (!RunSingle(editor_config, hooks)) {
            break;
        }
    }
}

void RasterRenderer::UpdateGlobalLightingData(
    RasterContext&      context,
    const RasterConfig& ui_config,
    const Camera&       camera
) {
    uint          csm_layers    = ui_config.shadow_csm_num_of_cascades;
    LightingData* lighting_data = &context.lighting_data;

    lighting_data->clip2world      = Transpose(camera.GetViewProjectionMatrixInv());
    lighting_data->light_count     = context.scene.cpu_scene().GetLightCount();
    lighting_data->camera_position = camera.GetPosition();

    // Shadow Parameters
    lighting_data->shadow_map_mode              = static_cast<int>(ui_config.shadow_map_mode);
    lighting_data->shadow_sampling_mode         = ui_config.shadow_sampling_mode;
    lighting_data->shadow_csm_num_of_cascades   = csm_layers;
    lighting_data->shadow_csm_sm_size           = ui_config.shadow_csm_sm_size;
    lighting_data->shadow_csm_visualize_cascade = ui_config.shadow_csm_visualize_cascade;

    // Shadow Map
    for (uint i = 0; i < csm_layers; i++) {
        lighting_data->cascade_shadow_map[i] = context.csm_data.shadow_map_textures[i].hdl;
    }
    lighting_data->point_shadow_map = context.point_shadow_data.shadow_cubes[0].handle;
    lighting_data->light_pos        = context.point_shadow_data.shadow_cubes[0].light_pos;
    lighting_data->light_radius     = context.point_shadow_data.shadow_cubes[0].far_plane;

    // Shadow Transform
    for (uint i = 0; i < csm_layers; i++) {
        lighting_data->world2shadow_clip[i] = Transpose(lighting_data->world2shadow_clip[i]);
    }
    lighting_data->world2view = Transpose(camera.GetViewMatrix());
    lighting_data->near_clip  = camera.GetNearClip();
    lighting_data->far_clip   = camera.GetFarClip();

    lighting_data->is_csm_blend_enabled = ui_config.shadow_csm_blend_option ? 1 : 0;
    // 注：此处不一定使用所有CSM，Shader中具体根据shadow_csm_num_of_cascades来决定

    // PCSS
    lighting_data->light_size_world = ui_config.shadow_pcss_light_size_world; //假定的光源大小，用于软阴影计算
    lighting_data->pcss_enabled     = ui_config.shadow_pcss_enabled ? 1 : 0;

    // BRDF
    {
        lighting_data->lut_ggx_emu_handle  = context.textures.lut_ggx_emu.hdl;
        lighting_data->lut_ggx_eavg_handle = context.textures.lut_ggx_eavg.hdl;

        lighting_data->brdf_enable_multi_scatter = ui_config.shading_brdf_enable_multi_scatter ? 1 : 0;
        lighting_data->brdf_NDF_mode             = static_cast<uint>(ui_config.shading_brdf_NDF_mode);
        lighting_data->brdf_G_mode               = static_cast<uint>(ui_config.shading_brdf_G_mode);
        lighting_data->brdf_G_is_ibl             = ui_config.shading_brdf_G_is_ibl ? 1 : 0;
    }

    context.cmd_list.CopyFrom(
        std::span<byte>((byte*)lighting_data, sizeof(LightingData)),
        context.lighting_data_buffer.buf->GetView()
    );
}

bool RasterRenderer::RunSingle(const SharedPtr<EditorConfig> editor_config, const EngineHooks& hooks) {
    auto& raster_context = *raster_context_ptr;
    auto& raster_config  = editor_config->raster_config;

    LogSceneLoadStatus(*editor_config);

    // MARK: 1. Tick Window
    auto window_state = TickWindowContext(hooks);

    bool skip_present = false;
    if (window_state == EWindowState::Hiding) {
        std::this_thread::yield(); // FIXME: 这个东西有用吗？
        skip_present = true;

    } else if (window_state == EWindowState::SizeChanged) {
        LOG_INFO("Size Changed.");

#if WITH_CUDA
        neural_ssr_tensor_rt_pass->ReleaseResource(raster_config);
        tensor_rt_pass->ReleaseResource();
        cuda_pass->ReleaseResource();
#endif
        raster_context.FreeFrameBuffers(false);
        raster_context.CreateFrameBuffers();
        // raster_context.UploadExternalFrameBuffers(); // 窗口大小变化时，外部纹理不会变化，所以不需要上传
        raster_context.AllocateFrameBuffers();
        ssr_pass->InvalidateHistory();
        ssr_ground_truth_pass->Invalidate(raster_config);
        if (raster_config.ssr_sequence_is_capturing) {
            raster_config.ssr_sequence_cancel_requested = true;
        }

#if WITH_CUDA
        tensor_rt_pass->RecreateResource(
            raster_context,
            raster_context.textures.ao_output_ambient_only.tex,
            raster_context.textures.depth_linear_sampler.tex->CastToTextureRef(),
            // 下面这个color，需要传入lighting_output，而非ao_output，因为模型的输入需要不带ao的color
            raster_context.textures.lighting_output.tex,
            raster_context.textures.camera_motion_vector.tex,
            raster_context.textures.ao_output_ambient_only_1.tex
        );
        cuda_pass->RecreateResource(raster_context.textures.ao_output.tex);
#endif

        if (hooks.on_raster_register_frame_buffers) {
            hooks.on_raster_register_frame_buffers(raster_context.GetDisplayableFrameBuffersView());
        }

    } else if (window_state == EWindowState::Default) {
        // do nothing

    } else {
        assert(false);
    }

    // MARK: 2. Tick UI
    if (hooks.on_tick_scripting) {
        hooks.on_tick_scripting(scene);
    }

    if (hooks.on_tick_test) {
        hooks.on_tick_test(scene);
    }

    if (hooks.on_tick_ui) {
        hooks.on_tick_ui(scene);
    }

    if (hooks.on_raster_register_frame_buffers) {
        hooks.on_raster_register_frame_buffers(raster_context.GetDisplayableFrameBuffersView());
    }

    TextureRef default_output_texture = raster_context.textures.output.tex;

    // MARK: 3. Run Render Passes

    if (scene.IsReady()) {
        // 处理场景加载过程中遗留的命令
        RasterTool::ExecuteScenePendingCommands(scene, device, gfx_queue);

        if (first_load) {
            first_load = false;

            // 随手加一句，避免出错（重构完毕后可以尝试去除）
            cmd_list.UpdateBindlessArray(bindless_array);
            gfx_queue.Execute(cmd_list.Submit());
            gfx_queue.Sync();
        }

        const float elapsed_time_seconds = GetElapsedTimeSeconds();

        ProcessSceneTestCaseRequests(editor_config->scene_test_case_config, scene, elapsed_time_seconds);

        auto& scene_test_case_runner = SceneTestCaseRunner::Get();

        const bool is_run_scene_test_case =
            scene_test_case_runner.HasActiveCase() || scene_test_case_runner.HasPendingCase();

        const auto& scene_tick_state = scene.Tick(is_run_scene_test_case);
        if (scene_tick_state || scene.HasPendingGpuSceneCommands()) {
            RasterTool::ExecuteScenePendingCommands(scene, device, gfx_queue);
        }

        auto& camera = scene.GetMainCamera().camera;

        {
            // Jitter Camera for SMAA T2x
            static uint8_t smaa_current_frame_index = 0;
            if (raster_config.aa_mode == EAaMode::SMAA_T2X) {

                smaa_current_frame_index ^= 1;
                static StaticArray<float2, 2> smaa_jitter = {float2(0.25f, -0.25f), float2(-0.25f, 0.25f)};
                camera.SetJitterMatrix(smaa_jitter[smaa_current_frame_index]);
            }
        }

        camera.Tick(editor_config);

        auto& sequence_capture                   = *ssr_sequence_capture;
        bool  sequence_expected_material_update  = false;
        raster_config.ssr_sequence_target_frames = std::max(raster_config.ssr_sequence_target_frames, 1);
        raster_config.ssr_sequence_record_stride = std::max(raster_config.ssr_sequence_record_stride, 1);

        if (!raster_config.ssr_is_ssr_enabled) {
            raster_config.ssr_sequence_record_requested      = false;
            raster_config.ssr_sequence_stop_record_requested = false;
            raster_config.ssr_sequence_capture_requested     = false;
            raster_config.ssr_export_requested               = false;
            if (sequence_capture.phase != SsrSequenceCaptureState::Phase::IDLE ||
                raster_config.ssr_sequence_is_recording || raster_config.ssr_sequence_is_capturing) {
                raster_config.ssr_sequence_cancel_requested = true;
            }
        }

        if (raster_config.ssr_sequence_cancel_requested) {
            raster_config.ssr_sequence_cancel_requested = false;
            if (raster_config.ssr_sequence_is_capturing) {
                ApplySsrCameraPose(camera, sequence_capture.original_camera);
                RestoreSsrDatasetMaterials(scene, sequence_capture.original_materials);
                raster_config.ssr_dataset_ground_roughness_override =
                    sequence_capture.original_ground_roughness_override;
                if (!sequence_capture.recorded_poses.empty()) {
                    sequence_capture.poses = sequence_capture.recorded_poses;
                }
                ssr_ground_truth_pass->Invalidate(raster_config);
            }
            sequence_capture.phase = SsrSequenceCaptureState::Phase::IDLE;
            sequence_capture.current_readback.reset();
            sequence_capture.original_materials.clear();
            sequence_capture.active_randomization        = {};
            raster_config.ssr_sequence_is_recording      = false;
            raster_config.ssr_sequence_is_capturing      = false;
            raster_config.ssr_sequence_capture_variation = 0;
            raster_config.ssr_gt_generation_requested    = false;
            LOG_INFO("Cancelled SSR sequence recording/capture.");
        }

        if (raster_config.ssr_sequence_record_requested) {
            raster_config.ssr_sequence_record_requested = false;
            sequence_capture.poses.clear();
            sequence_capture.recorded_poses.clear();
            sequence_capture.recording_anchor            = CaptureSsrCameraPose(camera);
            sequence_capture.recording_started           = false;
            sequence_capture.record_stride_counter       = 0;
            sequence_capture.phase                       = SsrSequenceCaptureState::Phase::RECORDING;
            raster_config.ssr_sequence_recorded_frames   = 0;
            raster_config.ssr_sequence_capture_frame     = 0;
            raster_config.ssr_sequence_capture_variation = 0;
            raster_config.ssr_sequence_is_recording      = true;
            raster_config.ssr_sequence_is_capturing      = false;
            LOG_INFO(
                "Recording {} SSR camera poses with a stride of {} render frames.",
                raster_config.ssr_sequence_target_frames,
                raster_config.ssr_sequence_record_stride
            );
        }

        if (raster_config.ssr_sequence_stop_record_requested) {
            raster_config.ssr_sequence_stop_record_requested = false;
            if (sequence_capture.phase == SsrSequenceCaptureState::Phase::RECORDING) {
                sequence_capture.phase                  = SsrSequenceCaptureState::Phase::IDLE;
                raster_config.ssr_sequence_is_recording = false;
            }
        }

        if (sequence_capture.phase == SsrSequenceCaptureState::Phase::RECORDING) {
            const SsrCameraPose current_pose = CaptureSsrCameraPose(camera);
            if (!sequence_capture.recording_started &&
                !SsrCameraPosesNearlyEqual(current_pose, sequence_capture.recording_anchor)) {
                sequence_capture.recording_started     = true;
                sequence_capture.record_stride_counter = 0;
            }
            if (sequence_capture.recording_started && sequence_capture.record_stride_counter == 0) {
                sequence_capture.poses.push_back(current_pose);
                raster_config.ssr_sequence_recorded_frames = static_cast<int>(sequence_capture.poses.size());
            }
            if (sequence_capture.recording_started) {
                sequence_capture.record_stride_counter =
                    (sequence_capture.record_stride_counter + 1) %
                    static_cast<uint>(raster_config.ssr_sequence_record_stride);
            }
            if (sequence_capture.poses.size() >=
                static_cast<size_t>(raster_config.ssr_sequence_target_frames)) {
                sequence_capture.phase                  = SsrSequenceCaptureState::Phase::IDLE;
                raster_config.ssr_sequence_is_recording = false;
                LOG_INFO("Finished recording {} SSR camera poses.", sequence_capture.poses.size());
            }
        }

        if (raster_config.ssr_sequence_capture_requested) {
            raster_config.ssr_sequence_capture_requested = false;
            const bool can_capture = !sequence_capture.poses.empty() && raster_config.ssr_is_ssr_enabled &&
                                     raster_config.aa_mode != EAaMode::SMAA_T2X;
            if (!can_capture) {
                LOG_WARNING(
                    "Cannot capture SSR sequence: record at least one pose, enable SSR, "
                    "and select a non-temporal AA mode."
                );
            } else {
                sequence_capture.original_camera = CaptureSsrCameraPose(camera);
                sequence_capture.recorded_poses  = sequence_capture.poses;
                sequence_capture.original_ground_roughness_override =
                    raster_config.ssr_dataset_ground_roughness_override;
                if (
                    raster_config.ssr_dataset_randomization_enabled &&
                    raster_config.ssr_dataset_randomize_base_color
                ) {
                    sequence_capture.original_materials = CaptureSsrRandomizableMaterials(scene);
                    if (sequence_capture.original_materials.empty()) {
                        LOG_WARNING(
                            "SSR dataset randomization found no opaque, non-emissive materials; "
                            "ground roughness and camera randomization can still be applied."
                        );
                    }
                } else {
                    sequence_capture.original_materials.clear();
                }
                sequence_capture.variation_index = 0;
                sequence_capture.variation_count =
                    raster_config.ssr_dataset_randomization_enabled ?
                        static_cast<uint>(std::clamp(raster_config.ssr_dataset_variation_count, 1, 64)) :
                        1u;
                sequence_capture.capture_index = 0;
                sequence_capture.current_readback.reset();
                sequence_capture.phase = SsrSequenceCaptureState::Phase::APPLY_RANDOMIZATION;
                raster_config.ssr_sequence_capture_frame     = 0;
                raster_config.ssr_sequence_capture_variation = 0;
                raster_config.ssr_sequence_is_recording      = false;
                raster_config.ssr_sequence_is_capturing      = true;
                raster_config.ssr_export_requested           = false;
                LOG_INFO(
                    "Capturing {} randomization variation(s) of a {}-frame SSR sequence.",
                    sequence_capture.variation_count,
                    sequence_capture.poses.size()
                );
            }
        }

        if (sequence_capture.phase == SsrSequenceCaptureState::Phase::APPLY_RANDOMIZATION) {
            sequence_capture.active_randomization = ApplySsrDatasetRandomization(
                scene,
                raster_config,
                sequence_capture.original_materials,
                sequence_capture.variation_index,
                sequence_capture.variation_count
            );
            if (sequence_capture.active_randomization.ground_roughness_override < 0.0f) {
                sequence_capture.active_randomization.ground_roughness_override =
                    sequence_capture.original_ground_roughness_override;
            }
            raster_config.ssr_dataset_ground_roughness_override =
                sequence_capture.active_randomization.ground_roughness_override;
            sequence_capture.poses = ApplySsrCameraRandomization(
                sequence_capture.recorded_poses, sequence_capture.active_randomization
            );
            sequence_capture.output_directory = ConfigManager::GetInstance().GetWorkspacePath() / "saved" /
                                                "ssr_dataset" /
                                                std::format("sequence_{:013}", MakeSsrSequenceId());
            sequence_capture.capture_index    = 0;
            sequence_capture.current_readback.reset();
            raster_config.ssr_sequence_capture_frame = 0;
            raster_config.ssr_sequence_capture_variation =
                static_cast<int>(sequence_capture.variation_index + 1);
            ssr_pass->InvalidateHistory();
            ssr_ground_truth_pass->Invalidate(raster_config);

            const bool material_upload_required = sequence_capture.active_randomization.enabled &&
                                                  !sequence_capture.original_materials.empty() &&
                                                  raster_config.ssr_dataset_randomize_base_color;
            sequence_capture.phase = material_upload_required ?
                                         SsrSequenceCaptureState::Phase::WAIT_RANDOMIZATION_UPLOAD :
                                         SsrSequenceCaptureState::Phase::APPLY_POSE;
            LOG_INFO(
                "Starting SSR dataset variation {}/{} with seed {} at '{}'.",
                sequence_capture.variation_index + 1,
                sequence_capture.variation_count,
                sequence_capture.active_randomization.seed,
                sequence_capture.output_directory.generic_string()
            );
        } else if (sequence_capture.phase == SsrSequenceCaptureState::Phase::WAIT_RANDOMIZATION_UPLOAD) {
            sequence_expected_material_update = true;
            sequence_capture.phase            = SsrSequenceCaptureState::Phase::APPLY_POSE;
        } else if (sequence_capture.phase == SsrSequenceCaptureState::Phase::RESTORE_MATERIALS) {
            RestoreSsrDatasetMaterials(scene, sequence_capture.original_materials);
            sequence_capture.phase = SsrSequenceCaptureState::Phase::WAIT_MATERIAL_RESTORE;
        } else if (sequence_capture.phase == SsrSequenceCaptureState::Phase::WAIT_MATERIAL_RESTORE) {
            sequence_expected_material_update = true;
            sequence_capture.phase            = SsrSequenceCaptureState::Phase::RESTORE_CAMERA;
        }

        if (sequence_capture.phase == SsrSequenceCaptureState::Phase::RESTORE_CAMERA) {
            ApplySsrCameraPose(camera, sequence_capture.original_camera);
            sequence_capture.poses = sequence_capture.recorded_poses;
            sequence_capture.original_materials.clear();
            sequence_capture.active_randomization        = {};
            raster_config.ssr_dataset_ground_roughness_override =
                sequence_capture.original_ground_roughness_override;
            sequence_capture.phase                       = SsrSequenceCaptureState::Phase::IDLE;
            raster_config.ssr_sequence_is_capturing      = false;
            raster_config.ssr_sequence_capture_variation = 0;
        } else if (
            sequence_capture.phase == SsrSequenceCaptureState::Phase::APPLY_POSE ||
            sequence_capture.phase == SsrSequenceCaptureState::Phase::ACCUMULATING_GT
        ) {
            ApplySsrCameraPose(camera, sequence_capture.poses[sequence_capture.capture_index]);
            if (sequence_capture.phase == SsrSequenceCaptureState::Phase::APPLY_POSE) {
                if (sequence_capture.capture_index == 0) {
                    ssr_pass->InvalidateHistory();
                }
                ssr_ground_truth_pass->Invalidate(raster_config);
                raster_config.ssr_gt_generation_requested = true;
                raster_config.ssr_gt_cancel_requested     = false;
            }
        }

        raster_context.Update(camera.GetDeltaTime());

        if (scene_tick_state.updated_transform) {
            raster_context.csm_data.shadow_cache_config_snapshot_valid = false;
            raster_context.InvalidateHiZHistory();
            ssr_pass->InvalidateHistory();
        }
        if (scene_tick_state) {
            ssr_pass->InvalidateDebugAccumulation();
            ssr_pass->InvalidateRayReuse();
            ssr_ground_truth_pass->Invalidate(raster_config);
            const bool received_only_expected_material_update =
                sequence_expected_material_update && scene_tick_state.updated_material &&
                !scene_tick_state.updated_light && !scene_tick_state.updated_transform &&
                !scene_tick_state.created_light && !scene_tick_state.created_material &&
                !scene_tick_state.created_transform && !scene_tick_state.destroyed_light &&
                !scene_tick_state.rebuilt_mesh && !scene_tick_state.rebuilt_rt_blas;
            if (raster_config.ssr_sequence_is_capturing && !received_only_expected_material_update) {
                ApplySsrCameraPose(camera, sequence_capture.original_camera);
                RestoreSsrDatasetMaterials(scene, sequence_capture.original_materials);
                sequence_capture.poses = sequence_capture.recorded_poses;
                sequence_capture.phase = SsrSequenceCaptureState::Phase::IDLE;
                sequence_capture.current_readback.reset();
                sequence_capture.original_materials.clear();
                sequence_capture.active_randomization        = {};
                raster_config.ssr_dataset_ground_roughness_override =
                    sequence_capture.original_ground_roughness_override;
                raster_config.ssr_sequence_is_capturing      = false;
                raster_config.ssr_sequence_capture_variation = 0;
                raster_config.ssr_gt_generation_requested    = false;
                LOG_WARNING(
                    "Cancelled SSR sequence capture because the scene changed. "
                    "Sequence capture requires static scene geometry and lighting."
                );
            }
        }

        // others
        // FIXME: 统一update scene
        // scene.GetGpuScene().UpdateRaytracingScene(cmd_list);

        // Shadow Depth Pass
        cmd_list.PushScopeWithTimeScope(RasterTool::GetShadowDepthPassProfileScopeName());
        shadow_depth_pass->Process(raster_context, raster_config, camera);
        cmd_list.PopScopeWithTimeScope();

        // Update Global Lighting Data
        UpdateGlobalLightingData(raster_context, raster_config, camera);

        // Geometry Pass
        cmd_list.PushScopeWithTimeScope(RasterTool::GetGeometryPassProfileScopeName());
        geometry_pass->Process(raster_context, raster_config, camera);
        cmd_list.PopScopeWithTimeScope();

        hiz_build_pass->Process(raster_context, raster_config);
        raster_context.CommitHiZHistory(camera.GetViewProjectionMatrix());

        // Directional Shadow Mask Pass
        directional_shadow_mask_pass->Process(raster_context, raster_config, camera);

        // Lighting Pass
        lighting_pass->Process(raster_context, raster_config, camera);

        //Env&Atmo Pass
        skybox_pass->Process(raster_context, raster_config, camera);

        // Post Process Passes
        // - Ambient Occlusion
        auto ao_result = ao_pass->Process(raster_context, raster_config, camera, time);

        rtao_denoiser_pass->ProcessInPlace(raster_context, raster_config, ao_result.ao_only_idx);
        ao_pass->CompositeAo(raster_context, raster_config, ao_result.ao_only);

        TextureWithHandle processing_image = raster_context.textures.ao_output;

        // - CUDA Pass
#if WITH_CUDA
        if (raster_config.ai_is_cuda_enabled) {
            processing_image = tensor_rt_pass->Process(raster_context, raster_config, ao_result.ao_only_idx);
        }
#endif

        // - Denoiser Pass (Bilateral Filter)
        processing_image = bfd_pass->Process(raster_context, raster_config, processing_image);

        // - Screen Space Reflection
        uint64 stochastic_frame_identity = time;
        uint32 stochastic_seed_base       = static_cast<uint32>(raster_config.ssr_stochastic_seed);
        if (raster_config.ssr_sequence_is_capturing) {
            stochastic_seed_base ^= HashSsrSeed(sequence_capture.active_randomization.seed);
            stochastic_frame_identity = sequence_capture.capture_index;
        }
        const uint32 stochastic_seed = MakeSsrStochasticSeed(
            stochastic_seed_base,
            stochastic_frame_identity
        );
        const TextureWithHandle ssr_input_image = processing_image;
        TextureWithHandle neural_recurrent_history{};
        bool neural_recurrent_history_valid = false;
#if WITH_CUDA
        const bool neural_runtime_enabled =
            raster_config.ssr_neural_enabled
            && raster_config.ssr_is_ssr_enabled
            && !raster_config.ssr_sequence_is_capturing
            && !raster_config.ssr_export_requested
            && !raster_config.ssr_constant_incident_radiance_test
            && !raster_config.ssr_radiance_decomposition_test;
        const bool neural_runtime_ready = neural_ssr_tensor_rt_pass->Prepare(
            raster_context,
            raster_config,
            neural_runtime_enabled
        );
        if (neural_runtime_ready) {
            neural_recurrent_history = raster_context.textures.ssr_neural_prediction;
            neural_recurrent_history_valid =
                neural_ssr_tensor_rt_pass->HasValidHistory();
        }
#endif
        TextureWithHandle realtime_ssr_image = ssr_pass->Process(
            raster_context,
            raster_config,
            camera,
            ssr_input_image,
            stochastic_seed,
            neural_recurrent_history,
            neural_recurrent_history_valid
        );
        processing_image = realtime_ssr_image;
#if WITH_CUDA
        if (neural_runtime_ready) {
            processing_image = neural_ssr_tensor_rt_pass->Process(
                raster_context,
                raster_config,
                ssr_input_image,
                realtime_ssr_image
            );
        }
        QueueSsrNeuralSnapshotExport(
            raster_context,
            raster_config,
            *neural_ssr_tensor_rt_pass,
            ssr_input_image,
            time,
            neural_runtime_ready
        );
#else
        raster_config.ssr_neural_model_ready = false;
        raster_config.ssr_neural_history_valid = false;
        raster_config.ssr_neural_status = "Neural SSR requires a WITH_CUDA TensorRT build";
#endif
        ssr_ground_truth_pass->Process(raster_context, raster_config, camera);

        if (sequence_capture.phase == SsrSequenceCaptureState::Phase::APPLY_POSE) {
            auto readback                  = MakeShared<SsrDatasetReadback>();
            readback->resolution           = raster_context.GetResolution();
            readback->frame_index          = time;
            readback->history_valid        = ssr_pass->HasValidTemporalOutput();
            readback->is_sequence_frame    = true;
            readback->sequence_frame_index = sequence_capture.capture_index;
            readback->sequence_length      = static_cast<uint>(sequence_capture.poses.size());
            readback->stochastic_glossy_enabled = raster_config.ssr_is_stochastic_glossy_enabled;
            readback->hiz_traversal_enabled     = raster_config.ssr_is_hiz_enabled;
            readback->constant_incident_radiance_test =
                raster_config.ssr_constant_incident_radiance_test;
            readback->radiance_decomposition_test =
                raster_config.ssr_radiance_decomposition_test;
            readback->ao_mode = static_cast<uint>(raster_config.ao_mode);
            readback->rtao_intensity = raster_config.rtao_intensity;
            readback->extra_ambient_enabled = raster_config.shading_enable_extra_ambient;
            readback->extra_ambient_intensity = raster_config.shading_extra_ambient_intensity;
            readback->shadow_map_mode = static_cast<uint>(raster_config.shadow_map_mode);
            readback->pcss_enabled = raster_config.shadow_pcss_enabled;
            readback->debug_accumulation_enabled = raster_config.ssr_is_debug_accumulation_enabled;
            readback->debug_accumulated_frames = raster_config.ssr_debug_accumulated_frames;
            readback->stochastic_seed           = stochastic_seed;
            readback->camera_pose          = sequence_capture.poses[sequence_capture.capture_index];
            readback->randomization        = sequence_capture.active_randomization;
            readback->output_directory     = sequence_capture.output_directory /
                                             std::format("frame_{:04}", sequence_capture.capture_index);
            readback->tensors.reserve(readback->radiance_decomposition_test ? 16 : 8);
            EnqueueSsrInputReadbacks(raster_context, readback);
            EnqueueSsrRadianceDecompositionInputReadbacks(raster_context, readback);
            // The SSR inputs and reprojection maps are copied now, while GT may take many later
            // render frames. Retain their destination storage until this submit
            // completes even if the user cancels the sequence in the meantime.
            raster_context.cmd_list.AddCallback([readback]() {
                (void)readback;
            });
            sequence_capture.current_readback = std::move(readback);
            sequence_capture.phase            = SsrSequenceCaptureState::Phase::ACCUMULATING_GT;
        }

        if (sequence_capture.phase == SsrSequenceCaptureState::Phase::ACCUMULATING_GT &&
            raster_config.ssr_gt_is_ready) {
            auto readback              = sequence_capture.current_readback;
            readback->ground_truth_spp = raster_config.ssr_gt_accumulated_spp;
            readback->ground_truth_max_path_bounces =
                static_cast<uint>(std::max(raster_config.ssr_gt_max_path_bounces, 1));
            EnqueueSsrGroundTruthReadback(raster_context, readback);
            EnqueueSsrRadianceDecompositionGroundTruthReadback(raster_context, readback);
            ScheduleSsrDatasetWrite(raster_context, readback);

            LOG_INFO(
                "Queued SSR sequence frame {}/{} at {} spp.",
                sequence_capture.capture_index + 1,
                sequence_capture.poses.size(),
                readback->ground_truth_spp
            );

            sequence_capture.current_readback.reset();
            ++sequence_capture.capture_index;
            raster_config.ssr_sequence_capture_frame = static_cast<int>(sequence_capture.capture_index);
            if (sequence_capture.capture_index >= sequence_capture.poses.size()) {
                ScheduleSsrSequenceManifestWrite(
                    raster_context,
                    sequence_capture.output_directory,
                    sequence_capture.poses,
                    readback->ground_truth_spp,
                    readback->ground_truth_max_path_bounces,
                    static_cast<uint>(raster_config.ssr_sequence_record_stride),
                    raster_config.ssr_is_stochastic_glossy_enabled,
                    raster_config.ssr_is_hiz_enabled,
                    raster_config.ssr_constant_incident_radiance_test,
                    raster_config.ssr_radiance_decomposition_test,
                    static_cast<uint32>(raster_config.ssr_stochastic_seed),
                    sequence_capture.active_randomization
                );
                LOG_INFO(
                    "Finished queuing SSR dataset variation {}/{} to '{}'.",
                    sequence_capture.variation_index + 1,
                    sequence_capture.variation_count,
                    sequence_capture.output_directory.generic_string()
                );
                ++sequence_capture.variation_index;
                if (sequence_capture.variation_index < sequence_capture.variation_count) {
                    sequence_capture.phase = SsrSequenceCaptureState::Phase::APPLY_RANDOMIZATION;
                } else if (
                    sequence_capture.active_randomization.enabled &&
                    !sequence_capture.original_materials.empty()
                ) {
                    sequence_capture.phase = SsrSequenceCaptureState::Phase::RESTORE_MATERIALS;
                } else {
                    sequence_capture.phase = SsrSequenceCaptureState::Phase::RESTORE_CAMERA;
                }
            } else {
                sequence_capture.phase = SsrSequenceCaptureState::Phase::APPLY_POSE;
            }
        }

        QueueSsrDatasetExport(
            raster_context,
            raster_config,
            time,
            ssr_pass->HasValidTemporalOutput(),
            stochastic_seed
        );

        // - Cooperative Ops
        processing_image = cooperative_ops_pass->Process(raster_context, raster_config, processing_image);

        // - Anti-aliasing
        processing_image = aa_pass->Process(raster_context, raster_config, camera, processing_image);

        // - Bloom Pass
        processing_image = bloom_pass->Process(raster_context, raster_config, processing_image);

        // - Tonemapping Pass
        processing_image = tonemapping_pass->Process(raster_context, raster_config, processing_image);

#if WITH_CUDA
        // The evaluation preview contract is already display-ready Reinhard
        // LDR. Present the preview render target directly after the normal HDR
        // postprocess chain so no scene composite, bloom, or tonemapping can
        // alter the network colors.
        if (neural_runtime_ready && raster_config.ssr_neural_view > 0) {
            processing_image = raster_context.textures.ssr_neural_composite;
        }
#endif

        if (hooks.on_ui_combine_pass) {
            default_output_texture = hooks.on_ui_combine_pass(
                ui_combine_pass.get(),
                cmd_list,
                raster_context.GetSelectedFrameBufferView(raster_config.selected_frame_buffer_index),
                raster_context.textures.ui_frame_buffer.tex,
                raster_context.textures.output.tex
            );
        } else {
            // Without editor UI composition, use the copy path directly instead of sampling an uninitialized
            // UI buffer through the combine shader.
            default_output_texture = ui_combine_pass->Process(
                cmd_list,
                true,
                resolution,
                float2(0.f, 0.f),
                float2(static_cast<float>(resolution.x), static_cast<float>(resolution.y)),
                TextureView(raster_context.textures.output.tex),
                processing_image.tex,
                {},
                raster_context.textures.output.tex
            );
        }

        // without test
        // FIXME: 统一advance frame
        // scene.GetRaytracingScene()->AdvanceFrame();

        // debug
        if (raster_config.debug_fps_limit_enable) {
            // sleep 1.0 / fps seconds
            // 虽然不精确，但简单
            std::this_thread::sleep_for(std::chrono::duration<double>(1.0 / raster_config.debug_fps_limit));
            LOG_DEBUG("FPS Limit Enabled: {}", raster_config.debug_fps_limit);
        }
    }

    // 因为目前Vulkan的输出信息会聚合后再print，所以我们需要轮询，打印出最后添加的信息
    device.FlushDebugMessages();

    if (hooks.on_render_gui) {
        hooks.on_render_gui(cmd_list, default_output_texture);
    }

    time++;
    /***
        currently using a phony timeline (any timeline signaled by copy queue) to remove error message from validation layer caused by host synced copy operations
        we're not waiting for the copy queue to finish, because operations we wanted are synced on host side, we use this timeline just to notifiy the validation layer
        that we've done flushing copy queue resources
        */
    gfx_queue.Execute(cmd_list.Submit().Signal(timeline, time).DeleteResources().TickProfiling());
    // RasterTool::TickAndLogProfiling(gfx_queue, editor_config->raster_config);

    if (!skip_present) {
        gfx_queue.Present(swapchain, default_output_texture);
        if (hooks.on_present_windows) {
            hooks.on_present_windows();
        }
    }

    if (hooks.on_is_need_reload && hooks.on_is_need_reload()) {
        return false; // break
    }

    return true;
}

} // namespace Moer::Render::Raster
