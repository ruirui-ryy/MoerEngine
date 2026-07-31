#include "core/common/Bindless.hlsl"
#include "core/common/Common.hlsl"
BINDLESS_BINDINGS(3, 2, 4, 5)
#include "pipelines/RasterCommon.hlsli"
#include "shared/raster/ShaderParameters.h"

[[vk::binding(0, 0)]] ConstantBuffer<Moer::SsrTemporalMatrixData> temporal_matrices;
[[vk::push_constant]] ConstantBuffer<Moer::SsrTemporalReprojectionParam> param;

struct SsrTemporalOutput {
    float4 glossy_history        : SV_Target0;
    float4 geometry_history      : SV_Target1;
    float4 history_write         : SV_Target2;
    float4 glossy_reprojection   : SV_Target3;
    float4 geometry_reprojection : SV_Target4;
};

bool is_finite_float2(float2 value) {
    return !any(isnan(value)) && !any(isinf(value));
}

bool is_finite_float3(float3 value) {
    return !any(isnan(value)) && !any(isinf(value));
}

bool is_uv_inside(float2 uv) {
    return all(uv > 0.0) && all(uv < 1.0);
}

bool project_to_previous_uv(float3 world_position, out float2 previous_uv) {
    float4 previous_clip = mul(
        temporal_matrices.previous_world2clip,
        float4(world_position, 1.0)
    );
    if (
        isnan(previous_clip.w)
        || isinf(previous_clip.w)
        || previous_clip.w <= 1e-6
    ) {
        previous_uv = float2(0.0, 0.0);
        return false;
    }

    float2 previous_ndc = previous_clip.xy / previous_clip.w;
    previous_uv = float2(
        previous_ndc.x * 0.5 + 0.5,
        -previous_ndc.y * 0.5 + 0.5
    );
    return is_finite_float2(previous_uv) && is_uv_inside(previous_uv);
}

float4 sample_reprojected_history(float2 previous_uv) {
    float3 history = TextureHandle(param.history_radiance_tex)
        .Sample2D<float4>(previous_uv)
        .rgb;
    return float4(history, 1.0);
}

SsrTemporalOutput main(float2 uv : TEXCOORD0) {
    SsrTemporalOutput output;
    output.glossy_history = float4(0.0, 0.0, 0.0, 0.0);
    output.geometry_history = float4(0.0, 0.0, 0.0, 0.0);
    output.glossy_reprojection = float4(0.0, 0.0, 0.0, 0.0);
    output.geometry_reprojection = float4(0.0, 0.0, 0.0, 0.0);

    float4 current_radiance =
        TextureHandle(param.current_radiance_tex).Sample2D<float4>(uv);
    output.history_write = current_radiance;

    if (param.history_valid == 0) {
        return output;
    }

    float4 current_hit_data =
        TextureHandle(param.current_hit_data_tex).Sample2D<float4>(uv);
    float4 current_lobe =
        TextureHandle(param.current_lobe_tex).Sample2D<float4>(uv);

    // Lobe direction is unit length for pixels that participated in SSR.
    // The other two terms retain coverage for rare projection failures.
    bool traced_pixel =
        dot(current_lobe.zw, current_lobe.zw) > 0.5
        || current_radiance.a > 0.5
        || current_hit_data.w > 0.0;
    if (!traced_pixel) {
        return output;
    }

    float primary_depth = TextureHandle(param.depth_tex).Sample2D<float>(uv);
    if (primary_depth < 1e-6) {
        return output;
    }

    float3 primary_position = WorldPosFromDepth(
        primary_depth,
        uv,
        temporal_matrices.clip2world
    );
    if (!is_finite_float3(primary_position)) {
        return output;
    }

    // Geometry reprojection remains available when the SSR ray misses,
    // making it useful for the paper's off-screen inpainting path.
    float2 previous_geometry_uv;
    if (project_to_previous_uv(primary_position, previous_geometry_uv)) {
        output.geometry_history =
            sample_reprojected_history(previous_geometry_uv);
        output.geometry_reprojection =
            float4(previous_geometry_uv, 1.0, 0.0);
    }

    // Glossy reprojection requires a valid secondary hit. Reflecting the
    // secondary point about the local tangent plane yields the virtual image
    // point whose previous projection tracks the reflected appearance.
    if (current_radiance.a <= 0.5 || !is_uv_inside(current_hit_data.xy)) {
        return output;
    }

    float secondary_depth =
        TextureHandle(param.depth_tex).Sample2D<float>(current_hit_data.xy);
    if (secondary_depth < 1e-6) {
        return output;
    }

    float3 secondary_position = WorldPosFromDepth(
        secondary_depth,
        current_hit_data.xy,
        temporal_matrices.clip2world
    );
    float3 normal = Raster::UnpackNormal(
        TextureHandle(param.normal_tex).Sample2D<float3>(uv)
    );
    float normal_length_squared = dot(normal, normal);
    if (
        !is_finite_float3(secondary_position)
        || !is_finite_float3(normal)
        || normal_length_squared <= 1e-8
    ) {
        return output;
    }
    normal *= rsqrt(normal_length_squared);

    float3 primary_to_secondary = secondary_position - primary_position;
    float3 virtual_position =
        secondary_position
        - 2.0 * normal * dot(primary_to_secondary, normal);

    float2 previous_glossy_uv;
    if (project_to_previous_uv(virtual_position, previous_glossy_uv)) {
        output.glossy_history =
            sample_reprojected_history(previous_glossy_uv);
        output.glossy_reprojection =
            float4(previous_glossy_uv, 1.0, 0.0);
    }
    return output;
}
