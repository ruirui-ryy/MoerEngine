#include "core/common/Common.hlsl"
#include "shared/raster/ShaderParameters.h"

[[vk::binding(0, 0)]] ConstantBuffer<Moer::SsrReuseMatrixData> matrices;
[[vk::binding(1, 0)]] Texture2D<float4> current_radiance_texture;
[[vk::binding(2, 0)]] Texture2D<float4> current_lobe_texture;
[[vk::binding(3, 0)]] Texture2D<float> depth_texture;
[[vk::binding(4, 0)]] Texture2D<float4> normal_texture;
[[vk::binding(5, 0)]] Texture2D<float4> metal_rough_ao_texture;
[[vk::binding(6, 0)]] Texture2D<float4> previous_reuse_texture;
[[vk::binding(7, 0)]] Texture2D<float4> previous_geometry_texture;
[[vk::binding(8, 0)]] RWTexture2D<float4> rw_reuse_texture;
[[vk::binding(9, 0)]] RWTexture2D<float4> rw_geometry_texture;
[[vk::push_constant]] ConstantBuffer<Moer::SsrReuseParam> param;

bool finite3(float3 value) {
    return !any(isnan(value)) && !any(isinf(value));
}

float3 world_pos_from_depth(float depth, float2 uv, float4x4 clip2world) {
    float4 clip = float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    float4 world = mul(clip2world, clip);
    return world.xyz / world.w;
}

bool traced_pixel(int2 pixel) {
    float4 radiance = current_radiance_texture.Load(int3(pixel, 0));
    float4 lobe = current_lobe_texture.Load(int3(pixel, 0));
    return radiance.a > 0.5 || dot(lobe.zw, lobe.zw) > 0.5;
}

bool project_previous(float3 world_position, out float3 previous_uvd) {
    float4 clip = mul(matrices.previous_world2clip, float4(world_position, 1.0));
    if (isnan(clip.w) || isinf(clip.w) || clip.w <= 1e-6) {
        previous_uvd = 0.0;
        return false;
    }
    float3 ndc = clip.xyz / clip.w;
    previous_uvd = float3(ndc.x * 0.5 + 0.5, -ndc.y * 0.5 + 0.5, ndc.z);
    return all(previous_uvd.xy > 0.0) && all(previous_uvd.xy < 1.0)
        && previous_uvd.z >= 0.0 && previous_uvd.z <= 1.0;
}

[numthreads(8, 8, 1)]
void main(uint3 dispatch_thread_id : SV_DispatchThreadID) {
    uint2 pixel = dispatch_thread_id.xy;
    if (any(pixel >= param.resolution)) {
        return;
    }

    float depth = depth_texture.Load(int3(pixel, 0));
    float3 normal = Raster::UnpackNormal(normal_texture.Load(int3(pixel, 0)).xyz);
    float normal_length2 = dot(normal, normal);
    if (depth < 1e-6 || !finite3(normal) || normal_length2 <= 1e-8) {
        rw_reuse_texture[pixel] = 0.0;
        rw_geometry_texture[pixel] = 0.0;
        return;
    }
    normal *= rsqrt(normal_length2);
    float roughness = metal_rough_ao_texture.Load(int3(pixel, 0)).y;
    rw_geometry_texture[pixel] = float4(normal, depth);

    if (!traced_pixel(int2(pixel))) {
        rw_reuse_texture[pixel] = 0.0;
        return;
    }

    float3 spatial_sum = 0.0;
    float spatial_weight_sum = 0.0;
    float3 neighborhood_min = float3(1e20, 1e20, 1e20);
    float3 neighborhood_max = 0.0;
    int radius = param.spatial_enabled != 0 ? int(param.spatial_radius) : 0;
    radius = clamp(radius, 0, 2);

    [loop]
    for (int y = -2; y <= 2; ++y) {
        [loop]
        for (int x = -2; x <= 2; ++x) {
            if (abs(x) > radius || abs(y) > radius) {
                continue;
            }
            int2 neighbor = clamp(
                int2(pixel) + int2(x, y),
                int2(0, 0),
                int2(param.resolution) - 1
            );
            if (!traced_pixel(neighbor)) {
                continue;
            }
            float neighbor_depth = depth_texture.Load(int3(neighbor, 0));
            float3 neighbor_normal =
                Raster::UnpackNormal(normal_texture.Load(int3(neighbor, 0)).xyz);
            float neighbor_normal_length2 = dot(neighbor_normal, neighbor_normal);
            if (neighbor_depth < 1e-6 || neighbor_normal_length2 <= 1e-8) {
                continue;
            }
            neighbor_normal *= rsqrt(neighbor_normal_length2);
            float neighbor_roughness = metal_rough_ao_texture.Load(int3(neighbor, 0)).y;
            float normal_similarity = dot(normal, neighbor_normal);
            float depth_difference = abs(depth - neighbor_depth);
            float roughness_difference = abs(roughness - neighbor_roughness);
            if (
                normal_similarity < param.normal_threshold
                || depth_difference > param.depth_threshold
                || roughness_difference > param.roughness_threshold
            ) {
                continue;
            }

            float weight = pow(saturate(normal_similarity), 16.0)
                * exp(-depth_difference / max(param.depth_threshold, 1e-6))
                * exp(-roughness_difference / max(param.roughness_threshold, 1e-6));
            float3 sample_value = current_radiance_texture.Load(int3(neighbor, 0)).rgb;
            if (!finite3(sample_value)) {
                sample_value = 0.0;
            }
            spatial_sum += sample_value * weight;
            spatial_weight_sum += weight;
            neighborhood_min = min(neighborhood_min, sample_value);
            neighborhood_max = max(neighborhood_max, sample_value);
        }
    }

    float3 current_value = spatial_weight_sum > 1e-6
        ? spatial_sum / spatial_weight_sum
        : 0.0;
    float history_count = 0.0;

    if (param.temporal_enabled != 0 && param.history_valid != 0) {
        float2 uv = (float2(pixel) + 0.5) / float2(param.resolution);
        float3 world_position = world_pos_from_depth(depth, uv, matrices.clip2world);
        float3 previous_uvd;
        if (finite3(world_position) && project_previous(world_position, previous_uvd)) {
            uint2 previous_pixel = min(
                uint2(previous_uvd.xy * param.resolution),
                param.resolution - 1u
            );
            float4 previous_geometry = previous_geometry_texture.Load(int3(previous_pixel, 0));
            float3 previous_normal = previous_geometry.xyz;
            float previous_normal_length2 = dot(previous_normal, previous_normal);
            bool geometry_valid = previous_geometry.w > 1e-6
                && previous_normal_length2 > 1e-8
                && abs(previous_geometry.w - previous_uvd.z) <= param.depth_threshold
                && dot(normal, previous_normal * rsqrt(previous_normal_length2))
                    >= param.normal_threshold;
            if (geometry_valid) {
                float4 previous_reuse = previous_reuse_texture.Load(int3(previous_pixel, 0));
                if (finite3(previous_reuse.rgb) && previous_reuse.a > 0.0) {
                    float3 range = max(neighborhood_max - neighborhood_min, 0.01);
                    float3 clipped_history = previous_reuse.rgb;
                    if (any(neighborhood_max > 1e-4)) {
                        clipped_history = clamp(
                            previous_reuse.rgb,
                            neighborhood_min - range,
                            neighborhood_max + range
                        );
                    }
                    history_count = min(previous_reuse.a, float(param.max_history));
                    current_value =
                        (current_value + clipped_history * history_count)
                        / (history_count + 1.0);
                }
            }
        }
    }

    rw_reuse_texture[pixel] = float4(current_value, min(history_count + 1.0, 65504.0));
}
