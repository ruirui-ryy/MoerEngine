#include "core/common/Bindless.hlsl"
#include "core/common/Common.hlsl"
#include "core/math/STL.hlsli"
BINDLESS_BINDINGS(3, 2, 4, 5)

#include "materials/Brdf.hlsli"
#include "pipelines/RasterCommon.hlsli"
#include "pipelines/postprocess/lighting_effects/SsrCommon.hlsli"
#include "shared/Geometry.h"
#include "shared/ShaderParameters.h"
#include "shared/raster/ShaderParameters.h"

[[vk::binding(0, 0)]] ConstantBuffer<Moer::LightingData> lighting_data;
[[vk::binding(1, 0)]] RWTexture2D<float4> rw_incident_radiance;
[[vk::binding(2, 0)]] RWTexture2D<float4> rw_primary_weight;
[[vk::binding(3, 0)]] RWTexture2D<float4> rw_hit_direct;
[[vk::binding(4, 0)]] RWTexture2D<float4> rw_primary_rt;
[[vk::binding(5, 0)]] RaytracingAccelerationStructure tlas;
[[vk::push_constant]] ConstantBuffer<Moer::SsrRadianceDiagnosticParam> param;

bool IsFinite3(float3 value) {
    return !any(isnan(value)) && !any(isinf(value));
}

float UintToUnitFloat(uint value) {
    return float(value >> 8u) * (1.0 / 16777216.0);
}

float2 StochasticSample(uint2 pixel, uint width) {
    uint pixel_index = pixel.y * width + pixel.x;
    uint state = STL::Sequence::HashCombine(
        STL::Sequence::Hash(param.stochastic_seed + 0x035f9f29u),
        pixel_index
    );
    state = STL::Sequence::Hash(state + 0x9e3779b9u);
    float x = UintToUnitFloat(state);
    state = STL::Sequence::Hash(state + 0x9e3779b9u);
    return float2(x, UintToUnitFloat(state));
}

float Luminance(float3 value) {
    return dot(max(value, 0.0), float3(0.2126, 0.7152, 0.0722));
}

float3 EvaluateBsdfCosine(
    float3 base_color,
    float metallic,
    float roughness,
    float3 normal,
    float3 view,
    float3 light_direction
) {
    if (dot(normal, light_direction) <= 0.0 || dot(normal, view) <= 0.0) {
        return 0.0;
    }
    float3 half_vector = normalize(view + light_direction);
    float NoL = saturate(dot(normal, light_direction));
    float NoV = saturate(dot(normal, view));
    float NoH = saturate(dot(normal, half_vector));
    float VoH = saturate(dot(view, half_vector));
    float clamped_roughness = max(roughness, 0.001);
    float3 diffuse_albedo = base_color * saturate(1.0 - metallic);
    float3 specular_f0 = lerp(float3(0.04, 0.04, 0.04), base_color, metallic);
    float3 fresnel = STL::BRDF::FresnelTerm(specular_f0, VoH);
    float distribution = STL::BRDF::DistributionTerm(clamped_roughness, NoH);
    float geometry = STL::BRDF::GeometryTermMod(
        clamped_roughness, NoL, NoV, VoH, NoH
    );
    float diffuse = STL::BRDF::DiffuseTerm(
        clamped_roughness, NoL, NoV, VoH
    ) * NoL;
    float3 specular = fresnel * distribution * geometry * NoL;
    return (1.0 - fresnel) * diffuse_albedo * diffuse + specular;
}

float3 EvaluateDirectLight(
    Moer::GLight light,
    float3 position,
    float3 normal,
    float3 view,
    float3 base_color,
    float metallic,
    float roughness
) {
    if (light.type == Moer::ELightType::Directional) {
        float3 L = normalize(-light.direction.xyz);
        return EvaluateBsdfCosine(
            base_color, metallic, roughness, normal, view, L
        ) * light.intensity * light.color.rgb;
    }
    if (light.type == Moer::ELightType::Point) {
        float3 to_light = light.position.xyz - position;
        float distance_squared = max(dot(to_light, to_light), 1e-6);
        float3 L = to_light * rsqrt(distance_squared);
        return EvaluateBsdfCosine(
            base_color, metallic, roughness, normal, view, L
        ) * light.intensity * light.color.rgb / (4.0 * PI * distance_squared);
    }
    return 0.0;
}

float LightVisibility(Moer::GLight light, float3 position, float3 normal) {
    float3 direction;
    float max_t;
    if (light.type == Moer::ELightType::Directional) {
        direction = normalize(-light.direction.xyz);
        max_t = lighting_data.far_clip;
    } else if (light.type == Moer::ELightType::Point) {
        float3 to_light = light.position.xyz - position;
        float distance_to_light = length(to_light);
        if (distance_to_light <= 0.003) {
            return 1.0;
        }
        direction = to_light / distance_to_light;
        max_t = max(distance_to_light - 0.003, 0.001);
    } else {
        return 1.0;
    }

    RayDesc ray;
    ray.Origin = position + normal * 0.002;
    ray.Direction = direction;
    ray.TMin = 0.001;
    ray.TMax = max_t;
    RayQuery<
        RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES |
        RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH |
        RAY_FLAG_FORCE_OPAQUE>
        query;
    query.TraceRayInline(tlas, RAY_FLAG_NONE, Moer::RTVM_ALL, ray);
    query.Proceed();
    return query.CommittedStatus() == COMMITTED_NOTHING ? 1.0 : 0.0;
}

float4 PrimaryRayRtAgreement(
    float3 origin,
    float3 direction,
    float3 screen_hit_position
) {
    float3 to_screen_hit = screen_hit_position - origin;
    float screen_hit_distance = length(to_screen_hit);
    float along_ray = dot(to_screen_hit, direction);
    float perpendicular_distance = length(
        to_screen_hit - direction * along_ray
    );
    float relative_perpendicular_error = perpendicular_distance
        / max(screen_hit_distance, 1e-4);
    float forward = along_ray > 0.0 ? 1.0 : 0.0;

    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = direction;
    ray.TMin = 0.001;
    ray.TMax = lighting_data.far_clip;
    RayQuery<
        RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES |
        RAY_FLAG_FORCE_OPAQUE>
        query;
    query.TraceRayInline(tlas, RAY_FLAG_NONE, Moer::RTVM_ALL, ray);
    query.Proceed();
    if (query.CommittedStatus() != COMMITTED_TRIANGLE_HIT) {
        return float4(
            0.0,
            0.0,
            relative_perpendicular_error,
            forward
        );
    }
    return float4(
        1.0,
        query.CommittedRayT() / max(screen_hit_distance, 1e-4),
        relative_perpendicular_error,
        forward
    );
}

bool SampleReflectionDirection(
    float2 random_sample,
    float3 normal,
    float3 view,
    float roughness,
    out float3 direction
) {
    float3x3 basis = STL::Geometry::GetBasis(normal);
    float3 view_local = STL::Geometry::RotateVector(basis, view);
    if (!IsFinite3(view_local) || view_local.z <= 1e-6) {
        direction = 0.0;
        return false;
    }
    float clamped_roughness = clamp(roughness, 1e-3, 1.0);
    float3 half_local = STL::ImportanceSampling::VNDF::GetRay(
        random_sample,
        float2(clamped_roughness, clamped_roughness),
        view_local,
        1.0
    );
    float3 reflected_local = reflect(-view_local, half_local);
    direction = normalize(STL::Geometry::RotateVectorInverse(basis, reflected_local));
    return IsFinite3(direction) && reflected_local.z > 1e-6;
}

[numthreads(8, 8, 1)]
void main(uint2 pixel : SV_DispatchThreadID) {
    uint width;
    uint height;
    rw_incident_radiance.GetDimensions(width, height);
    uint2 resolution = uint2(width, height);
    if (any(pixel >= resolution)) {
        return;
    }

    float4 radiance = TextureHandle(param.radiance_tex).GetTexture2D<float4>().Load(int3(pixel, 0));
    if (radiance.a <= 0.5) {
        rw_incident_radiance[pixel] = 0.0;
        rw_primary_weight[pixel] = 0.0;
        rw_hit_direct[pixel] = 0.0;
        rw_primary_rt[pixel] = 0.0;
        return;
    }

    float2 uv = (float2(pixel) + 0.5) / float2(resolution);
    float2 hit_uv = TextureHandle(param.hit_data_tex).GetTexture2D<float4>().Load(int3(pixel, 0)).xy;
    if (any(hit_uv < 0.0) || any(hit_uv > 1.0)) {
        rw_incident_radiance[pixel] = 0.0;
        rw_primary_weight[pixel] = 0.0;
        rw_hit_direct[pixel] = 0.0;
        rw_primary_rt[pixel] = 0.0;
        return;
    }

    float primary_depth = TextureHandle(param.depth_tex).Sample2D<float>(uv);
    float3 primary_position = WorldPosFromDepth(primary_depth, uv, param.clip2world);
    float3 normal = normalize(Raster::UnpackNormal(
        TextureHandle(param.normal_tex).Sample2D<float3>(uv)
    ));
    float3 view = normalize(param.camera_position - primary_position);
    float2 metallic_roughness =
        TextureHandle(param.metal_rough_tex).Sample2D<float2>(uv);
    float roughness = metallic_roughness.y;
    if (
        param.force_ground_enable_ssr != 0
        && param.ground_roughness_override >= 0.0
        && normal.y >= param.ground_normal_threshold
    ) {
        roughness = saturate(param.ground_roughness_override);
    }

    float3 direction = normalize(reflect(-view, normal));
    if (param.stochastic_seed != 0 && roughness > 0.01) {
        if (!SampleReflectionDirection(
                StochasticSample(pixel, width),
                normal,
                view,
                roughness,
                direction
            )) {
            rw_incident_radiance[pixel] = 0.0;
            rw_primary_weight[pixel] = 0.0;
            rw_hit_direct[pixel] = 0.0;
            rw_primary_rt[pixel] = 0.0;
            return;
        }
    }

    float3 incident = TextureHandle(param.color_tex).Sample2D<float3>(hit_uv);
    float3 base_color = TextureHandle(param.base_color_tex).GetTexture2D<float4>().Load(int3(pixel, 0)).rgb;
    float3 weight = Ssr::PrimarySpecularSampleWeight(
        normal,
        view,
        direction,
        base_color,
        metallic_roughness.x,
        roughness
    );
    if (!IsFinite3(incident) || !IsFinite3(weight)) {
        rw_incident_radiance[pixel] = 0.0;
        rw_primary_weight[pixel] = 0.0;
        rw_hit_direct[pixel] = 0.0;
        rw_primary_rt[pixel] = 0.0;
        return;
    }

    rw_incident_radiance[pixel] = float4(max(incident, 0.0), 1.0);
    rw_primary_weight[pixel] = float4(max(weight, 0.0), 1.0);

    float hit_depth = TextureHandle(param.depth_tex).Sample2D<float>(hit_uv);
    float3 hit_position = WorldPosFromDepth(hit_depth, hit_uv, param.clip2world);
    // Match the realtime SSR trace origin exactly. GT deliberately uses a
    // smaller self-intersection bias and is reported separately.
    float3 primary_ray_origin = primary_position + normal * 0.1;
    rw_primary_rt[pixel] = PrimaryRayRtAgreement(
        primary_ray_origin,
        direction,
        hit_position
    );
    float3 hit_camera_normal = normalize(Raster::UnpackNormal(
        TextureHandle(param.normal_tex).Sample2D<float3>(hit_uv)
    ));
    float3 hit_view = normalize(primary_position - hit_position);
    float3 hit_normal = hit_camera_normal;
    if (dot(hit_normal, hit_view) < 0.0) {
        hit_normal = -hit_normal;
    }
    float3 hit_base_color = TextureHandle(param.base_color_tex).Sample2D<float3>(hit_uv);
    float2 hit_metal_rough = TextureHandle(param.metal_rough_tex).Sample2D<float2>(hit_uv);
    float3 camera_view = normalize(param.camera_position - hit_position);
    float3 camera_view_unshadowed_direct = 0.0;
    float3 unshadowed_direct = 0.0;
    float3 rt_visible_direct = 0.0;
    ArrayBuffer light_buffer = ArrayBuffer(param.light_buf_hdl);
    for (uint light_index = 0; light_index < lighting_data.light_count; ++light_index) {
        Moer::GLight light = light_buffer.Load<Moer::GLight>(light_index);
        if (
            light.type != Moer::ELightType::Directional
            && light.type != Moer::ELightType::Point
        ) {
            continue;
        }
        float3 direct = EvaluateDirectLight(
            light,
            hit_position,
            hit_normal,
            hit_view,
            hit_base_color,
            hit_metal_rough.x,
            hit_metal_rough.y
        );
        camera_view_unshadowed_direct += EvaluateDirectLight(
            light,
            hit_position,
            hit_camera_normal,
            camera_view,
            hit_base_color,
            hit_metal_rough.x,
            hit_metal_rough.y
        );
        float visibility = LightVisibility(light, hit_position, hit_normal);
        unshadowed_direct += direct;
        rt_visible_direct += direct * visibility;
    }
    if (
        !IsFinite3(camera_view_unshadowed_direct)
        || !IsFinite3(unshadowed_direct)
        || !IsFinite3(rt_visible_direct)
    ) {
        rw_hit_direct[pixel] = 0.0;
        return;
    }
    rw_hit_direct[pixel] = float4(
        Luminance(camera_view_unshadowed_direct),
        Luminance(unshadowed_direct),
        Luminance(rt_visible_direct),
        1.0
    );
}
