#include "core/common/Bindless.hlsl"
#include "core/common/Common.hlsl"
BINDLESS_BINDINGS(3, 2, 4, 5)

#include "materials/Brdf.hlsli"
#include "shared/Geometry.h"
#include "shared/ShaderParameters.h"
#include "shared/utils/MoerMath.hlsli"
#include "shared/utils/Packing.h"

#include "core/math/STL.hlsli"
#include "pipelines/RasterCommon.hlsli"
#include "pipelines/raytracing/inline/RaytracingCommon.hlsli"
#include "pipelines/postprocess/lighting_effects/SsrCommon.hlsli"

[[vk::binding(0, 0)]] ConstantBuffer<Moer::LightingData> lighting_data;
[[vk::binding(1, 0)]] Texture2D<float> depth_texture;
[[vk::binding(2, 0)]] Texture2D<float4> normal_texture;
[[vk::binding(3, 0)]] Texture2D<float4> metal_rough_ao_texture;
[[vk::binding(4, 0)]] Texture2D<float4> base_color_texture;
[[vk::binding(5, 0)]] TextureCube<float4> environment_texture;
[[vk::binding(6, 0)]] SamplerState environment_sampler;
[[vk::binding(7, 0)]] RWTexture2D<float4> rw_accumulation;
[[vk::binding(8, 0)]] RWTexture2D<float4> rw_ground_truth;
[[vk::binding(9, 0)]] RWTexture2D<float4> rw_ground_truth_preview;
[[vk::binding(10, 0)]] RaytracingAccelerationStructure tlas;
[[vk::binding(11, 0)]] RWTexture2D<float4> rw_environment_accumulation;
[[vk::push_constant]] ConstantBuffer<Moer::SsrGroundTruthParam> param;

uint Hash(uint value) {
    value ^= value >> 16u;
    value *= 0x7feb352du;
    value ^= value >> 15u;
    value *= 0x846ca68bu;
    value ^= value >> 16u;
    return value;
}

float Random01(inout uint state) {
    state = Hash(state);
    return (float(state) + 0.5) * (1.0 / 4294967296.0);
}

bool IsFinite3(float3 value) {
    return !any(isnan(value)) && !any(isinf(value));
}

bool IsFinite1(float value) {
    return !isnan(value) && !isinf(value);
}

bool IsValidRay(RayDesc ray) {
    return IsFinite3(ray.Origin)
        && IsFinite3(ray.Direction)
        && dot(ray.Direction, ray.Direction) > 1e-8
        && IsFinite1(ray.TMin)
        && IsFinite1(ray.TMax)
        && ray.TMin >= 0.0
        && ray.TMax > ray.TMin;
}

bool IsForcedGroundPixel(float3 normal) {
    return param.force_ground_enable_ssr != 0
        && normal.y >= param.ground_normal_threshold;
}

bool IsReflectiveTrainingPixel(float3 normal, float2 metallic_roughness) {
    if (IsForcedGroundPixel(normal)) {
        return true;
    }
    return metallic_roughness.x >= param.metallic_threshold
        && metallic_roughness.y <= param.roughness_threshold;
}

Moer::GBufferPassParams GetGeometryParams() {
    Moer::GBufferPassParams result = (Moer::GBufferPassParams)0;
    result.primitive_buf_hdl            = param.primitive_buf_hdl;
    result.material_buf_hdl             = param.material_buf_hdl;
    result.position_buf_hdl             = param.position_buf_hdl;
    result.packed_normal_buf_hdl        = param.packed_normal_buf_hdl;
    result.packed_tangent_buf_hdl       = param.packed_tangent_buf_hdl;
    result.texcoord0_buf_hdl            = param.texcoord0_buf_hdl;
    result.index_buf_hdl                = param.index_buf_hdl;
    result.rt_instance_buf_hdl          = param.rt_instance_buf_hdl;
    result.rt_primitive_table_buf_hdl   = param.rt_primitive_table_buf_hdl;
    return result;
}

bool TraceOpaque(
    RayDesc ray,
    out uint instance_id,
    out uint geometry_id,
    out uint primitive_id,
    out float2 barycentrics,
    out float hit_t,
    out bool backface
) {
    if (!IsValidRay(ray)) {
        instance_id = geometry_id = primitive_id = 0;
        barycentrics = 0.0;
        hit_t = 0.0;
        backface = false;
        return false;
    }

    RayQuery<
        RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES |
        RAY_FLAG_FORCE_OPAQUE>
        query;
    query.TraceRayInline(tlas, RAY_FLAG_NONE, Moer::RTVM_ALL, ray);
    query.Proceed();

    if (query.CommittedStatus() != COMMITTED_TRIANGLE_HIT) {
        instance_id = geometry_id = primitive_id = 0;
        barycentrics = 0.0;
        hit_t = 0.0;
        backface = false;
        return false;
    }

    instance_id  = query.CommittedInstanceID();
    geometry_id  = query.CommittedGeometryIndex();
    primitive_id = query.CommittedPrimitiveIndex();
    barycentrics = query.CommittedTriangleBarycentrics();
    hit_t        = query.CommittedRayT();
    backface     = !query.CommittedTriangleFrontFace();
    return true;
}

bool IsVisible(float3 origin, float3 direction, float max_t) {
    RayDesc shadow_ray;
    shadow_ray.Origin    = origin;
    shadow_ray.Direction = direction;
    shadow_ray.TMin      = 0.001;
    shadow_ray.TMax      = max_t;

    if (!IsValidRay(shadow_ray)) {
        return false;
    }

    RayQuery<
        RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES |
        RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH |
        RAY_FLAG_FORCE_OPAQUE>
        query;
    query.TraceRayInline(tlas, RAY_FLAG_NONE, Moer::RTVM_ALL, shadow_ray);
    query.Proceed();
    return query.CommittedStatus() == COMMITTED_NOTHING;
}

float LightVisibility(Moer::GLight light, float3 position, float3 normal) {
    if (light.type == Moer::ELightType::Directional) {
        float3 direction = normalize(-light.direction.xyz);
        return IsVisible(position + normal * 0.002, direction, lighting_data.far_clip) ? 1.0 : 0.0;
    }
    if (light.type == Moer::ELightType::Point) {
        float3 to_light = light.position.xyz - position;
        float distance_to_light = length(to_light);
        if (distance_to_light <= 0.003) {
            return 1.0;
        }
        return IsVisible(
            position + normal * 0.002,
            to_light / distance_to_light,
            max(distance_to_light - 0.003, 0.001)
        ) ? 1.0 : 0.0;
    }
    return 1.0;
}

float3 EvaluateBsdfCosine(
    Moer::MaterialSample material,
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
    float roughness = max(material.roughness, 0.001);

    float3 fresnel = STL::BRDF::FresnelTerm(material.specular_f0, VoH);
    float distribution = STL::BRDF::DistributionTerm(roughness, NoH);
    float geometry = STL::BRDF::GeometryTermMod(roughness, NoL, NoV, VoH, NoH);
    float diffuse = STL::BRDF::DiffuseTerm(roughness, NoL, NoV, VoH) * NoL;
    float3 specular = fresnel * distribution * geometry * NoL;
    return (1.0 - fresnel) * material.diffuse_albedo * diffuse + specular;
}

float3 EvaluateDirectLight(
    Moer::MaterialSample material,
    Moer::GLight light,
    float3 position,
    float3 normal,
    float3 view
) {
    if (light.type == Moer::ELightType::Directional) {
        float3 L = normalize(-light.direction.xyz);
        return EvaluateBsdfCosine(material, normal, view, L)
            * light.intensity * light.color.rgb;
    }
    if (light.type == Moer::ELightType::Point) {
        float3 to_light = light.position.xyz - position;
        float distance_squared = max(dot(to_light, to_light), 1e-6);
        float3 L = to_light * rsqrt(distance_squared);
        return EvaluateBsdfCosine(material, normal, view, L)
            * light.intensity * light.color.rgb
            / (4.0 * PI * distance_squared);
    }
    return 0.0;
}

struct PathSurface {
    float3 position;
    float3 normal;
    float3 view;
    Moer::MaterialSample material;
};

PathSurface GetPathSurface(
    RayDesc ray,
    uint instance_id,
    uint geometry_id,
    uint primitive_id,
    float2 barycentrics,
    float hit_t,
    bool backface
) {
    PathSurface surface = (PathSurface)0;
    Moer::GeometryRecord geometry = Moer::GetGeometryRecordFrom(
        GetGeometryParams(),
        instance_id,
        geometry_id,
        primitive_id,
        barycentrics,
        Moer::EGA_All,
        backface
    );
    surface.material = Moer::SampleGeometryMaterial(
        geometry,
        0.0,
        0.0,
        0.0,
        Moer::EMA_All
    );

    surface.position = ray.Origin + ray.Direction * hit_t;
    surface.normal   = normalize(surface.material.normal);
    surface.view     = normalize(-ray.Direction);
    if (dot(surface.normal, surface.view) < 0.0) {
        surface.normal = -surface.normal;
    }
    return surface;
}

float3 EvaluatePathDirectLighting(PathSurface surface) {
    float3 radiance = 0.0;
    ArrayBuffer light_buffer = ArrayBuffer(param.light_buf_hdl);
    for (uint light_index = 0; light_index < lighting_data.light_count; ++light_index) {
        Moer::GLight light = light_buffer.Load<Moer::GLight>(light_index);
        if (
            light.type != Moer::ELightType::Directional
            && light.type != Moer::ELightType::Point
        ) {
            continue;
        }
        float visibility = LightVisibility(light, surface.position, surface.normal);
        radiance += EvaluateDirectLight(
            surface.material,
            light,
            surface.position,
            surface.normal,
            surface.view
        ) * visibility;
    }
    return max(radiance, 0.0);
}

void ClearEnvironmentDiagnostic(uint2 pixel) {
    if (param.radiance_decomposition_test != 0) {
        rw_environment_accumulation[pixel] = 0.0;
    }
}

float Luminance(float3 value) {
    return dot(max(value, 0.0), float3(0.2126, 0.7152, 0.0722));
}

bool SamplePathBsdf(
    PathSurface surface,
    inout uint rng,
    out float3 direction,
    out float3 sample_weight
) {
    float diffuse_importance = Luminance(surface.material.diffuse_albedo);
    float specular_importance = Luminance(surface.material.specular_f0);
    float importance_sum = diffuse_importance + specular_importance;
    float diffuse_probability = importance_sum > 1e-6
        ? diffuse_importance / importance_sum
        : 0.5;
    diffuse_probability = clamp(diffuse_probability, 0.05, 0.95);

    float3x3 basis = STL::Geometry::GetBasis(surface.normal);
    float2 random_uv = float2(Random01(rng), Random01(rng));
    if (Random01(rng) < diffuse_probability) {
        float3 local_direction = STL::ImportanceSampling::Cosine::GetRay(random_uv);
        direction = normalize(STL::Geometry::RotateVectorInverse(basis, local_direction));
    } else {
        float3 view_local = STL::Geometry::RotateVector(basis, surface.view);
        float roughness = max(surface.material.roughness, 0.001);
        float3 half_local = STL::ImportanceSampling::VNDF::GetRay(
            random_uv,
            float2(roughness, roughness),
            view_local,
            1.0
        );
        float3 reflected_local = reflect(-view_local, half_local);
        direction = normalize(STL::Geometry::RotateVectorInverse(basis, reflected_local));
    }

    float NoL = saturate(dot(surface.normal, direction));
    float NoV = saturate(dot(surface.normal, surface.view));
    if (!IsFinite3(direction) || NoL <= 0.0 || NoV <= 0.0) {
        direction = 0.0;
        sample_weight = 0.0;
        return false;
    }

    float3 half_vector = normalize(surface.view + direction);
    float NoH = saturate(dot(surface.normal, half_vector));
    float diffuse_pdf = STL::ImportanceSampling::Cosine::GetPDF(NoL);
    float specular_pdf = STL::ImportanceSampling::VNDF::GetPDF(
        NoV,
        NoH,
        max(surface.material.roughness, 0.001)
    );
    float mixture_pdf =
        diffuse_probability * diffuse_pdf
        + (1.0 - diffuse_probability) * specular_pdf;
    if (isnan(mixture_pdf) || isinf(mixture_pdf) || mixture_pdf <= 1e-7) {
        direction = 0.0;
        sample_weight = 0.0;
        return false;
    }

    sample_weight = EvaluateBsdfCosine(
        surface.material,
        surface.normal,
        surface.view,
        direction
    ) / mixture_pdf;
    return IsFinite3(sample_weight) && any(sample_weight > 0.0);
}

float3 TracePath(
    float3 origin,
    float3 direction,
    inout uint rng,
    out float3 environment_contribution,
    out bool environment_reached
) {
    float3 radiance = 0.0;
    float3 throughput = 1.0;
    environment_contribution = 0.0;
    environment_reached = false;
    if (
        !IsFinite3(origin)
        || !IsFinite3(direction)
        || !IsFinite1(lighting_data.far_clip)
        || lighting_data.far_clip <= 0.001
    ) {
        return 0.0;
    }

    RayDesc ray;
    ray.Origin    = origin;
    ray.Direction = direction;
    ray.TMin      = 0.001;
    ray.TMax      = lighting_data.far_clip;

    for (uint bounce = 0; bounce < param.max_path_bounces; ++bounce) {
        uint instance_id;
        uint geometry_id;
        uint primitive_id;
        float2 barycentrics;
        float hit_t;
        bool backface;
        if (!TraceOpaque(
                ray,
                instance_id,
                geometry_id,
                primitive_id,
                barycentrics,
                hit_t,
                backface
            )) {
            float3 environment_radiance = environment_texture.SampleLevel(
                environment_sampler,
                ray.Direction,
                0.0
            ).rgb * param.environment_scale;
            radiance += throughput * environment_radiance;
            environment_contribution += throughput * environment_radiance;
            environment_reached = true;
            break;
        }

        if (!IsFinite1(hit_t) || hit_t < ray.TMin || hit_t > ray.TMax) {
            break;
        }

        PathSurface surface = GetPathSurface(
            ray,
            instance_id,
            geometry_id,
            primitive_id,
            barycentrics,
            hit_t,
            backface
        );
        if (
            !IsFinite3(surface.position)
            || !IsFinite3(surface.normal)
            || dot(surface.normal, surface.normal) <= 1e-6
        ) {
            break;
        }

        radiance += throughput * (
            max(surface.material.emissive, 0.0)
            + EvaluatePathDirectLighting(surface)
        );

        if (bounce + 1u >= param.max_path_bounces) {
            break;
        }

        float3 next_direction;
        float3 bounce_weight;
        if (!SamplePathBsdf(surface, rng, next_direction, bounce_weight)) {
            break;
        }
        throughput *= bounce_weight;
        if (!IsFinite3(throughput) || all(throughput <= 1e-6)) {
            break;
        }

        if (bounce >= 2u) {
            float continuation_probability = clamp(max(
                throughput.x,
                max(throughput.y, throughput.z)
            ), 0.05, 0.95);
            if (Random01(rng) > continuation_probability) {
                break;
            }
            throughput /= continuation_probability;
        }

        ray.Origin    = surface.position + surface.normal * 0.002;
        ray.Direction = next_direction;
        ray.TMin      = 0.001;
        ray.TMax      = lighting_data.far_clip;
    }

    return max(radiance, 0.0);
}

float3 SampleGgxReflection(
    float3 normal,
    float3 view_direction,
    float roughness,
    float2 random_uv
) {
    if (roughness <= 0.01) {
        return normalize(reflect(-view_direction, normal));
    }
    float3x3 basis = STL::Geometry::GetBasis(normal);
    float3 view_local = STL::Geometry::RotateVector(basis, view_direction);
    float3 half_local = STL::ImportanceSampling::VNDF::GetRay(
        random_uv,
        float2(max(roughness, 0.001), max(roughness, 0.001)),
        view_local,
        1.0
    );
    float3 reflected_local = reflect(-view_local, half_local);
    return normalize(STL::Geometry::RotateVectorInverse(basis, reflected_local));
}

[numthreads(8, 8, 1)]
void main(uint2 pixel_position : SV_DispatchThreadID) {
    uint output_width;
    uint output_height;
    rw_ground_truth.GetDimensions(output_width, output_height);
    uint2 output_resolution = uint2(output_width, output_height);
    if (any(pixel_position >= output_resolution)) {
        return;
    }

    float2 uv =
        (float2(pixel_position) + 0.5)
        / max(float2(output_resolution), float2(1.0, 1.0));
    float depth = depth_texture.Load(int3(pixel_position, 0));
    float3 packed_normal = normal_texture.Load(int3(pixel_position, 0)).rgb;
    float3 normal = Raster::UnpackNormal(packed_normal);
    float2 metallic_roughness =
        metal_rough_ao_texture.Load(int3(pixel_position, 0)).rg;
    float3 base_color =
        base_color_texture.Load(int3(pixel_position, 0)).rgb;

    if (depth <= 1e-6) {
        rw_accumulation[pixel_position] = 0.0;
        rw_ground_truth[pixel_position] = 0.0;
        rw_ground_truth_preview[pixel_position] = 0.0;
        ClearEnvironmentDiagnostic(pixel_position);
        return;
    }

    if (!IsFinite3(normal) || dot(normal, normal) <= 1e-6) {
        rw_accumulation[pixel_position] = 0.0;
        rw_ground_truth[pixel_position] = 0.0;
        rw_ground_truth_preview[pixel_position] = 0.0;
        ClearEnvironmentDiagnostic(pixel_position);
        return;
    }

    bool forced_ground = IsForcedGroundPixel(normal);
    if (!IsReflectiveTrainingPixel(normal, metallic_roughness)) {
        rw_accumulation[pixel_position] = 0.0;
        rw_ground_truth[pixel_position] = 0.0;
        rw_ground_truth_preview[pixel_position] = 0.0;
        ClearEnvironmentDiagnostic(pixel_position);
        return;
    }

    normal = normalize(normal);
    float primary_roughness =
        forced_ground && param.ground_roughness_override >= 0.0
        ? saturate(param.ground_roughness_override)
        : metallic_roughness.y;
    float3 primary_position = WorldPosFromDepth(depth, uv, lighting_data.clip2world);
    float3 position_to_camera = lighting_data.camera_position - primary_position;
    float position_distance_squared = dot(position_to_camera, position_to_camera);
    float far_clip = lighting_data.far_clip;
    if (
        !IsFinite3(primary_position)
        || !IsFinite3(position_to_camera)
        || !IsFinite1(position_distance_squared)
        || !IsFinite1(far_clip)
        || position_distance_squared <= 1e-8
        || far_clip <= 0.001
        || position_distance_squared > far_clip * far_clip * 1.01
    ) {
        rw_accumulation[pixel_position] = 0.0;
        rw_ground_truth[pixel_position] = 0.0;
        rw_ground_truth_preview[pixel_position] = 0.0;
        ClearEnvironmentDiagnostic(pixel_position);
        return;
    }
    float3 view_direction = position_to_camera * rsqrt(position_distance_squared);

    float4 accumulation =
        param.reset_accumulation != 0
        ? float4(0.0, 0.0, 0.0, 0.0)
        : rw_accumulation[pixel_position];
    float4 environment_accumulation = 0.0;
    if (param.radiance_decomposition_test != 0) {
        environment_accumulation = param.reset_accumulation != 0
            ? 0.0
            : rw_environment_accumulation[pixel_position];
    }

    uint pixel_index =
        pixel_position.x + pixel_position.y * output_resolution.x;

    for (uint sample_index = 0; sample_index < param.samples_this_frame; ++sample_index) {
        uint global_sample_index = param.accumulated_spp + sample_index;
        uint rng = Hash(pixel_index ^ Hash(global_sample_index + 1u));
        float2 random_uv = float2(Random01(rng), Random01(rng));
        float3 direction = param.constant_incident_radiance_test != 0
            ? normalize(reflect(-view_direction, normal))
            : SampleGgxReflection(
                normal,
                view_direction,
                primary_roughness,
                random_uv
            );
        accumulation.a += 1.0;
        if (!IsFinite3(direction) || dot(direction, normal) <= 0.0) {
            continue;
        }

        float3 environment_contribution = 0.0;
        bool environment_reached = false;
        float3 sample_radiance = param.constant_incident_radiance_test != 0
            ? float3(1.0, 1.0, 1.0)
            : TracePath(
                primary_position + normal * 0.002,
                direction,
                rng,
                environment_contribution,
                environment_reached
            );
        if (IsFinite3(sample_radiance)) {
            float3 sample_weight = Ssr::PrimarySpecularSampleWeight(
                normal,
                view_direction,
                direction,
                base_color,
                metallic_roughness.x,
                primary_roughness
            );
            accumulation.rgb += sample_radiance * sample_weight;
            if (param.radiance_decomposition_test != 0) {
                environment_accumulation.rgb +=
                    environment_contribution * sample_weight;
                environment_accumulation.a += environment_reached ? 1.0 : 0.0;
            }
        }
    }

    rw_accumulation[pixel_position] = accumulation;
    if (param.radiance_decomposition_test != 0) {
        rw_environment_accumulation[pixel_position] = environment_accumulation;
    }
    float3 resolved = accumulation.a > 0.0
        ? accumulation.rgb / accumulation.a
        : 0.0;
    rw_ground_truth[pixel_position] = float4(resolved, 1.0);

    // Display-only exposure and gamma. The exported ground-truth tensor keeps
    // the untouched linear HDR value written above.
    float3 preview = 1.0 - exp(-resolved * max(param.preview_exposure, 0.0));
    preview = pow(saturate(preview), 1.0 / 2.2);
    rw_ground_truth_preview[pixel_position] = float4(preview, 1.0);
}
