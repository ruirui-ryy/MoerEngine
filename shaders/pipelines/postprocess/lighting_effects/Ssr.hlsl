#include "core/common/Bindless.hlsl"
#include "core/common/Common.hlsl"
#include "core/math/STL.hlsli"
BINDLESS_BINDINGS(3, 2, 4, 5)
#include "pipelines/RasterCommon.hlsli"
#include "shared/raster/ShaderParameters.h"

[[vk::push_constant]] ConstantBuffer<Moer::SsrPipelineBindlessParam> param;

struct SsrHit {
    float3 radiance;
    float2 hit_uv;
    float3 hit_world_position;
    float  hit_distance;
    float  edge_factor;
    float4 glossy_lobe;
    bool   valid;
    bool   left_screen;
    bool   invalid_value;
};

struct SsrOutput {
    float4 composite : SV_Target0;
    float4 radiance  : SV_Target1;
    float4 hit_data  : SV_Target2;
    float4 lobe      : SV_Target3;
};

float linearize_depth(float depth) {
    // Convert reverse-Z depth to a positive view-space distance.
    return param.near_clip * param.far_clip
        / (param.far_clip + (1.0 - depth) * (param.near_clip - param.far_clip));
}

float get_depth(float2 uv) {
    return TextureHandle(param.depth_tex).Sample2D<float>(uv);
}

bool should_apply_ssr(float2 uv) {
    if (param.ssr_is_force_ground_enable_ssr == 1) {
        float3 normal =
            Raster::UnpackNormal(TextureHandle(param.normal_tex).Sample2D<float3>(uv));
        if (normal.y + 0.001 >= 1.0) {
            return true;
        }
    }

    float2 metallic_roughness =
        TextureHandle(param.gbuffer_metal_rough_ao).Sample2D<float2>(uv);

    if (metallic_roughness.x < param.ssr_metallic_threshold) {
        return false;
    }
    if (metallic_roughness.y > param.ssr_roughness_threshold) {
        return false;
    }
    return true;
}

bool is_uv_inside(float2 uv) {
    return all(uv >= 0.0) && all(uv <= 1.0);
}

bool is_uvd_inside(float3 uvd) {
    return is_uv_inside(uvd.xy) && uvd.z >= 0.0 && uvd.z <= 1.0;
}

bool is_finite_float(float value) {
    return !isnan(value) && !isinf(value);
}

bool is_finite_float2(float2 value) {
    return !any(isnan(value)) && !any(isinf(value));
}

bool is_finite_float3(float3 value) {
    return !any(isnan(value)) && !any(isinf(value));
}

bool is_finite_float4(float4 value) {
    return !any(isnan(value)) && !any(isinf(value));
}

float compute_edge_factor(float2 projected_uv) {
    float2 centered_uv = projected_uv * 2.0 - 1.0;
    return clamp(dot(centered_uv, centered_uv), 0.0, 2.0);
}

float compute_normalized_hit_distance(
    float3 primary_hit_position,
    float3 secondary_hit_position
) {
    float d1 = distance(param.camera_position, primary_hit_position);
    float d2 = distance(primary_hit_position, secondary_hit_position);
    return saturate(d2 / max(d1 + d2, 1e-6));
}

bool project_world_to_uvd(float3 position, out float3 uvd) {
    float4 clip_position = mul(param.world2clip, float4(position, 1.0));
    if (!is_finite_float(clip_position.w) || abs(clip_position.w) <= 1e-6) {
        uvd = float3(0.0, 0.0, 0.0);
        return false;
    }

    float3 ndc = clip_position.xyz / clip_position.w;
    uvd = float3(ndc.x * 0.5 + 0.5, -ndc.y * 0.5 + 0.5, ndc.z);
    return is_finite_float3(uvd);
}

bool project_world_direction_to_screen(
    float3 direction,
    out float2 projected_direction
) {
    float4 clip_direction = mul(param.world2clip, float4(direction, 0.0));
    if (
        !is_finite_float(clip_direction.w)
        || abs(clip_direction.w) <= 1e-6
    ) {
        projected_direction = float2(0.0, 0.0);
        return false;
    }

    float2 ndc = clip_direction.xy / clip_direction.w;
    projected_direction = float2(ndc.x * 0.5, -ndc.y * 0.5);
    return is_finite_float2(projected_direction);
}

float4 compute_projected_glossy_lobe(
    float3 normal,
    float3 view_direction,
    float3 pure_reflection_direction,
    float  roughness
) {
    float2 pure_reflection_screen;
    if (
        !project_world_direction_to_screen(
            pure_reflection_direction,
            pure_reflection_screen
        )
    ) {
        return float4(0.0, 0.0, 0.0, 0.0);
    }

    float pure_reflection_screen_length_squared =
        dot(pure_reflection_screen, pure_reflection_screen);
    float2 major_axis =
        pure_reflection_screen_length_squared > 1e-8
        ? pure_reflection_screen * rsqrt(pure_reflection_screen_length_squared)
        : float2(1.0, 0.0);
    float2 minor_axis = float2(-major_axis.y, major_axis.x);

    float3x3 local_basis = STL::Geometry::GetBasis(normal);
    float3 view_local =
        STL::Geometry::RotateVector(local_basis, view_direction);
    if (!is_finite_float3(view_local) || view_local.z <= 1e-6) {
        return float4(0.0, 0.0, major_axis);
    }

    float clamped_roughness = clamp(roughness, 1e-3, 1.0);
    float major_radius = 0.0;
    float minor_radius = 0.0;
    uint valid_sample_count = 0;

    // Four deterministic low-discrepancy samples cover the 2D uniform
    // variables consumed by VNDF without introducing temporal noise.
    [unroll]
    for (uint sample_index = 0; sample_index < 4; sample_index++) {
        float radical_inverse =
            float(sample_index & 1u) * 0.5
            + float((sample_index >> 1u) & 1u) * 0.25;
        float2 sample_uv = float2(
            (float(sample_index) + 0.5) * 0.25,
            radical_inverse + 0.125
        );
        float3 half_vector_local =
            STL::ImportanceSampling::VNDF::GetRay(
                sample_uv,
                float2(clamped_roughness, clamped_roughness),
                view_local,
                1.0
            );
        float3 reflected_local =
            reflect(-view_local, half_vector_local);
        if (
            !is_finite_float3(reflected_local)
            || reflected_local.z <= 1e-6
        ) {
            continue;
        }

        float3 reflected_world = normalize(
            STL::Geometry::RotateVectorInverse(local_basis, reflected_local)
        );
        float2 reflected_screen;
        if (
            !is_finite_float3(reflected_world)
            || !project_world_direction_to_screen(
                reflected_world,
                reflected_screen
            )
        ) {
            continue;
        }

        float2 lobe_offset = reflected_screen - pure_reflection_screen;
        major_radius = max(
            major_radius,
            abs(dot(lobe_offset, major_axis))
        );
        minor_radius = max(
            minor_radius,
            abs(dot(lobe_offset, minor_axis))
        );
        valid_sample_count++;
    }

    if (valid_sample_count == 0) {
        return float4(0.0, 0.0, major_axis);
    }

    // Screen-space radii larger than the full viewport carry no additional
    // useful information and are clamped to keep the feature numerically stable.
    major_radius = min(major_radius, 2.0);
    minor_radius = min(minor_radius, 2.0);
    return float4(major_radius, minor_radius, major_axis);
}

float3 sample_reflection_radiance(float2 uv) {
    return TextureHandle(param.color_tex).Sample2D<float4>(uv).rgb;
}

float uint_to_unit_float(uint value) {
    // Retain the high 24 bits so the conversion is exactly representable in
    // float and always remains in [0, 1).
    return float(value >> 8u) * (1.0 / 16777216.0);
}

float2 stochastic_sample_uv(float2 uv) {
    uint2 resolution = max(uint2(param.resolution), uint2(1u, 1u));
    uint2 pixel = min(uint2(uv * param.resolution), resolution - 1u);
    uint pixel_index = pixel.y * resolution.x + pixel.x;
    uint state = STL::Sequence::HashCombine(
        STL::Sequence::Hash(param.ssr_stochastic_seed + 0x035f9f29u),
        pixel_index
    );
    state = STL::Sequence::Hash(state + 0x9e3779b9u);
    float x = uint_to_unit_float(state);
    state = STL::Sequence::Hash(state + 0x9e3779b9u);
    return float2(x, uint_to_unit_float(state));
}

bool sample_stochastic_reflection_direction(
    float2 uv,
    float3 normal,
    float3 view_direction,
    float roughness,
    out float3 reflected_world
) {
    float3x3 local_basis = STL::Geometry::GetBasis(normal);
    float3 view_local = STL::Geometry::RotateVector(local_basis, view_direction);
    if (!is_finite_float3(view_local) || view_local.z <= 1e-6) {
        reflected_world = float3(0.0, 0.0, 0.0);
        return false;
    }

    float clamped_roughness = clamp(roughness, 1e-3, 1.0);
    float3 half_vector_local = STL::ImportanceSampling::VNDF::GetRay(
        stochastic_sample_uv(uv),
        float2(clamped_roughness, clamped_roughness),
        view_local,
        1.0
    );
    float3 reflected_local = reflect(-view_local, half_vector_local);
    if (!is_finite_float3(reflected_local) || reflected_local.z <= 1e-6) {
        reflected_world = float3(0.0, 0.0, 0.0);
        return false;
    }

    reflected_world = normalize(
        STL::Geometry::RotateVectorInverse(local_basis, reflected_local)
    );
    return is_finite_float3(reflected_world)
        && dot(reflected_world, normal) > 1e-6;
}

SsrHit make_ssr_miss() {
    SsrHit hit;
    hit.radiance           = float3(0.0, 0.0, 0.0);
    hit.hit_uv             = float2(0.0, 0.0);
    hit.hit_world_position = float3(0.0, 0.0, 0.0);
    hit.hit_distance       = 0.0;
    hit.edge_factor        = 0.0;
    hit.glossy_lobe        = float4(0.0, 0.0, 0.0, 0.0);
    hit.valid              = false;
    hit.left_screen        = false;
    hit.invalid_value      = false;
    return hit;
}

SsrHit trace_ssr(
    float3 primary_hit_position,
    float3 ray_origin,
    float3 step_direction,
    float  jitter
) {
    SsrHit result = make_ssr_miss();
    float3 test_point = ray_origin;
    float2 last_projected_uv = float2(0.5, 0.5);

    for (uint i = 0; i < param.ssr_sample_count; i++) {
        float3 last_point = test_point;
        test_point += step_direction * pow(float(i + 1) + jitter, 1.46);

        float3 uvd;
        if (!project_world_to_uvd(test_point, uvd)) {
            result.invalid_value = true;
            return result;
        }

        if (!is_uvd_inside(uvd)) {
            result.left_screen = true;
            result.edge_factor = compute_edge_factor(uvd.xy);
            return result;
        }

        last_projected_uv = uvd.xy;

        float raw_sample_depth = get_depth(uvd.xy);
        if (raw_sample_depth < 1e-6) {
            continue;
        }

        float sample_depth = linearize_depth(raw_sample_depth);
        float test_depth = linearize_depth(uvd.z);
        bool magic_formula =
            (test_depth - sample_depth)
            < 0.001 * (1.0 + test_depth * 200.0 + float(i));

        if (sample_depth < test_depth && magic_formula) {
            float3 search_direction = test_point - last_point;
            float3 search_point = last_point;
            float search_sign = 1.0;
            float hit_raw_depth = raw_sample_depth;

            // TODO: replace this binary search with Hi-Z traversal.
            for (uint j = 0; j < 4; j++) {
                search_direction *= 0.5;
                search_point += search_direction * search_sign;

                if (!project_world_to_uvd(search_point, uvd)) {
                    SsrHit invalid_hit = make_ssr_miss();
                    invalid_hit.invalid_value = true;
                    return invalid_hit;
                }

                if (!is_uvd_inside(uvd)) {
                    SsrHit offscreen_hit = make_ssr_miss();
                    offscreen_hit.left_screen = true;
                    offscreen_hit.edge_factor = compute_edge_factor(uvd.xy);
                    return offscreen_hit;
                }

                last_projected_uv = uvd.xy;
                hit_raw_depth = get_depth(uvd.xy);
                if (hit_raw_depth < 1e-6) {
                    result.edge_factor = compute_edge_factor(last_projected_uv);
                    return result;
                }

                sample_depth = linearize_depth(hit_raw_depth);
                test_depth = linearize_depth(uvd.z);
                search_sign = (sample_depth < test_depth) ? -1.0 : 1.0;
            }

            float3 hit_world_position =
                WorldPosFromDepth(hit_raw_depth, uvd.xy, param.clip2world);

            result.radiance = sample_reflection_radiance(uvd.xy);
            result.hit_uv = uvd.xy;
            result.hit_world_position = hit_world_position;
            result.hit_distance =
                compute_normalized_hit_distance(primary_hit_position, hit_world_position);
            result.edge_factor = compute_edge_factor(uvd.xy);
            result.valid = true;

            if (
                !is_finite_float3(result.radiance)
                || !is_finite_float2(result.hit_uv)
                || !is_finite_float3(result.hit_world_position)
                || !is_finite_float(result.hit_distance)
                || !is_finite_float(result.edge_factor)
            ) {
                SsrHit invalid_hit = make_ssr_miss();
                invalid_hit.invalid_value = true;
                return invalid_hit;
            }

            return result;
        }
    }

    result.edge_factor = compute_edge_factor(last_projected_uv);
    return result;
}

SsrHit evaluate_ssr(float2 uv, out float reflection_weight) {
    reflection_weight = 0.0;

    float primary_depth = get_depth(uv);
    if (primary_depth < 1e-6) {
        return make_ssr_miss();
    }

    float3 normal =
        Raster::UnpackNormal(TextureHandle(param.normal_tex).Sample2D<float3>(uv));
    float normal_length_squared = dot(normal, normal);
    if (!is_finite_float3(normal) || normal_length_squared <= 1e-8) {
        SsrHit invalid_hit = make_ssr_miss();
        invalid_hit.invalid_value = !is_finite_float3(normal);
        return invalid_hit;
    }
    normal *= rsqrt(normal_length_squared);

    float3 primary_hit_position =
        WorldPosFromDepth(primary_depth, uv, param.clip2world);
    if (!is_finite_float3(primary_hit_position)) {
        SsrHit invalid_hit = make_ssr_miss();
        invalid_hit.invalid_value = true;
        return invalid_hit;
    }

    float3 camera_to_pixel = primary_hit_position - param.camera_position;
    float camera_to_pixel_length_squared = dot(camera_to_pixel, camera_to_pixel);
    if (
        !is_finite_float3(camera_to_pixel)
        || camera_to_pixel_length_squared <= 1e-8
    ) {
        SsrHit invalid_hit = make_ssr_miss();
        invalid_hit.invalid_value = !is_finite_float3(camera_to_pixel);
        return invalid_hit;
    }
    camera_to_pixel *= rsqrt(camera_to_pixel_length_squared);

    float3 pure_reflection_direction = normalize(reflect(camera_to_pixel, normal));
    if (!is_finite_float3(pure_reflection_direction)) {
        SsrHit invalid_hit = make_ssr_miss();
        invalid_hit.invalid_value = true;
        return invalid_hit;
    }

    reflection_weight =
        0.02 + 0.98 * pow(1.0 - dot(pure_reflection_direction, normal), 2.0);

    float jitter = param.ssr_is_enable_jitter != 0
        ? fmod(uv.x * param.resolution.x + uv.y * param.resolution.y, 4.0) * 0.25
        : 0.0;

    float3 ray_origin = primary_hit_position + normal * 0.1;

    float roughness =
        TextureHandle(param.gbuffer_metal_rough_ao).Sample2D<float2>(uv).y;
    if (
        param.ssr_is_force_ground_enable_ssr == 1
        && param.ssr_ground_roughness_override >= 0.0
        && normal.y + 0.001 >= 1.0
    ) {
        roughness = saturate(param.ssr_ground_roughness_override);
    }
    float4 glossy_lobe = compute_projected_glossy_lobe(
        normal,
        -camera_to_pixel,
        pure_reflection_direction,
        roughness
    );

    float3 trace_direction = pure_reflection_direction;
    bool valid_trace_direction = true;
    if (param.ssr_stochastic_seed != 0) {
        valid_trace_direction = sample_stochastic_reflection_direction(
            uv,
            normal,
            -camera_to_pixel,
            roughness,
            trace_direction
        );
    }

    if (!valid_trace_direction) {
        SsrHit result = make_ssr_miss();
        result.glossy_lobe = is_finite_float4(glossy_lobe)
            ? glossy_lobe
            : float4(0.0, 0.0, 0.0, 0.0);
        result.invalid_value = !is_finite_float4(glossy_lobe);
        return result;
    }

    SsrHit result = trace_ssr(
        primary_hit_position,
        ray_origin,
        trace_direction * param.ssr_step_base,
        jitter
    );
    if (!is_finite_float4(glossy_lobe)) {
        result.glossy_lobe = float4(0.0, 0.0, 0.0, 0.0);
        result.invalid_value = true;
    } else {
        result.glossy_lobe = glossy_lobe;
    }
    return result;
}

float3 composite_ssr(
    float3 input_color,
    SsrHit hit,
    float reflection_weight
) {
    if (param.ssr_is_composite_enabled == 0 || !hit.valid) {
        return input_color;
    }

    return lerp(input_color, hit.radiance, saturate(reflection_weight));
}

float3 visualize_ssr_debug(SsrHit hit) {
    if (hit.invalid_value) {
        return float3(1.0, 0.0, 1.0);
    }

    switch (param.ssr_debug_view) {
        case Moer::SSR_DEBUG_RADIANCE:
            return hit.radiance;
        case Moer::SSR_DEBUG_HIT_MASK:
            return hit.valid
                ? float3(1.0, 1.0, 1.0)
                : float3(0.0, 0.0, 0.0);
        case Moer::SSR_DEBUG_HIT_UV:
            return float3(hit.hit_uv, 0.0);
        case Moer::SSR_DEBUG_HIT_DISTANCE:
            return float3(
                hit.hit_distance,
                hit.hit_distance,
                hit.hit_distance
            );
        case Moer::SSR_DEBUG_EDGE_FACTOR:
            return float3(
                hit.edge_factor * 0.5,
                hit.edge_factor * 0.5,
                hit.edge_factor * 0.5
            );
        case Moer::SSR_DEBUG_LOBE_RADII:
            return float3(
                saturate(hit.glossy_lobe.x * 16.0),
                saturate(hit.glossy_lobe.y * 16.0),
                0.0
            );
        case Moer::SSR_DEBUG_LOBE_DIRECTION:
            return float3(hit.glossy_lobe.zw * 0.5 + 0.5, 0.0);
        default:
            return float3(0.0, 0.0, 0.0);
    }
}

SsrOutput main(float2 uv : TEXCOORD0) {
    SsrOutput output;
    output.composite = float4(0.0, 0.0, 0.0, 0.0);
    output.radiance = float4(0.0, 0.0, 0.0, 0.0);
    output.hit_data = float4(0.0, 0.0, 0.0, 0.0);
    output.lobe = float4(0.0, 0.0, 0.0, 0.0);

    float3 input_color =
        TextureHandle(param.color_tex).Sample2D<float4>(uv).rgb;
    SsrHit hit = make_ssr_miss();
    float reflection_weight = 0.0;

    bool trace_pixel =
        param.ssr_is_ssr_enabled != 0
        && should_apply_ssr(uv);

    if (trace_pixel) {
        hit = evaluate_ssr(uv, reflection_weight);
    }

    float3 display_color =
        composite_ssr(input_color, hit, reflection_weight);

    if (param.ssr_debug_view != Moer::SSR_DEBUG_NONE) {
        display_color = visualize_ssr_debug(hit);
    }

    output.composite = float4(display_color, 1.0);
    output.radiance = float4(hit.radiance, hit.valid ? 1.0 : 0.0);
    output.hit_data = float4(
        hit.valid ? hit.hit_uv : float2(0.0, 0.0),
        hit.valid ? hit.hit_distance : 0.0,
        hit.edge_factor
    );
    output.lobe = hit.glossy_lobe;
    return output;
}
