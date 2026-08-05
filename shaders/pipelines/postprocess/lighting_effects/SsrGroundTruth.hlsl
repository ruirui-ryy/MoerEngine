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

[[vk::binding(0, 0)]] ConstantBuffer<Moer::SsrGroundTruthFrameData> frame_data;
[[vk::binding(1, 0)]] ConstantBuffer<Moer::LightingData> lighting_data;
[[vk::binding(2, 0)]] Texture2D<float> depth_texture;
[[vk::binding(3, 0)]] Texture2D<float4> normal_texture;
[[vk::binding(4, 0)]] Texture2D<float4> metal_rough_ao_texture;
[[vk::binding(5, 0)]] Texture2D<float4> base_color_texture;
[[vk::binding(6, 0)]] TextureCube<float4> environment_texture;
[[vk::binding(7, 0)]] SamplerState environment_sampler;
[[vk::binding(8, 0)]] RWTexture2D<float4> rw_accumulation;
[[vk::binding(9, 0)]] RWTexture2D<float4> rw_ground_truth;
[[vk::binding(10, 0)]] RWTexture2D<float4> rw_ground_truth_preview;
[[vk::binding(11, 0)]] RaytracingAccelerationStructure tlas;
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

bool IsForcedGroundPixel(float3 normal) {
    return param.force_ground_enable_ssr != 0 && normal.y + 0.001 >= 1.0;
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
    result.primitive_buf_hdl            = frame_data.primitive_buf_hdl;
    result.material_buf_hdl             = frame_data.material_buf_hdl;
    result.position_buf_hdl             = frame_data.position_buf_hdl;
    result.packed_normal_buf_hdl        = frame_data.packed_normal_buf_hdl;
    result.packed_tangent_buf_hdl       = frame_data.packed_tangent_buf_hdl;
    result.texcoord0_buf_hdl            = frame_data.texcoord0_buf_hdl;
    result.index_buf_hdl                = frame_data.index_buf_hdl;
    result.rt_instance_buf_hdl          = frame_data.rt_instance_buf_hdl;
    result.rt_primitive_table_buf_hdl   = frame_data.rt_primitive_table_buf_hdl;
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

float3 EvaluateDirectLight(
    BRDFContext brdf,
    Moer::GLight light,
    float3 position
) {
    if (light.type == Moer::ELightType::Directional) {
        float3 L = normalize(-light.direction.xyz);
        float NoL = saturate(dot(brdf.N, L));
        brdf.UpdatePerLight(
            light.intensity * light.color.rgb,
            L,
            TextureHandle(lighting_data.lut_ggx_emu_handle).SampleLevel<float3>(
                float2(NoL, brdf.roughness)
            )
        );
        return brdf.Evaluate();
    }
    if (light.type == Moer::ELightType::Point) {
        float3 to_light = light.position.xyz - position;
        float distance_squared = max(dot(to_light, to_light), 1e-6);
        float3 L = to_light * rsqrt(distance_squared);
        float NoL = saturate(dot(brdf.N, L));
        brdf.UpdatePerLight(
            light.intensity * light.color.rgb,
            L,
            TextureHandle(lighting_data.lut_ggx_emu_handle).SampleLevel<float3>(
                float2(NoL, brdf.roughness)
            )
        );
        return brdf.Evaluate() / (4.0 * PI * distance_squared);
    }
    if (
        light.type == Moer::ELightType::Environment
        || light.type == Moer::ELightType::Ambient
        || light.type == Moer::ELightType::Spot
    ) {
        return light.intensity * light.color.rgb;
    }
    return 0.0;
}

float3 EvaluateHitRadiance(
    RayDesc ray,
    uint instance_id,
    uint geometry_id,
    uint primitive_id,
    float2 barycentrics,
    float hit_t,
    bool backface
) {
    Moer::GeometryRecord geometry = Moer::GetGeometryRecordFrom(
        GetGeometryParams(),
        instance_id,
        geometry_id,
        primitive_id,
        barycentrics,
        Moer::EGA_All,
        backface
    );
    Moer::MaterialSample material = Moer::SampleGeometryMaterial(
        geometry,
        0.0,
        0.0,
        0.0,
        Moer::EMA_All
    );

    float3 position = ray.Origin + ray.Direction * hit_t;
    float3 normal   = normalize(material.normal);
    float3 view     = normalize(-ray.Direction);
    if (dot(normal, view) < 0.0) {
        normal = -normal;
    }

    float NoV = saturate(dot(normal, view));
    BRDFContext brdf;
    brdf.Init(
        material.roughness,
        material.base_color,
        material.metalness,
        normal,
        view,
        TextureHandle(lighting_data.lut_ggx_emu_handle).SampleLevel<float3>(
            float2(NoV, material.roughness)
        ),
        TextureHandle(lighting_data.lut_ggx_eavg_handle).SampleLevel<float3>(
            float2(0.0, material.roughness)
        )
    );
    brdf.SetConfig(
        lighting_data.brdf_enable_multi_scatter,
        lighting_data.brdf_NDF_mode,
        lighting_data.brdf_G_mode,
        lighting_data.brdf_G_is_ibl
    );

    float3 environment_diffuse =
        environment_texture.SampleLevel(environment_sampler, normal, 0.0).rgb
        * param.environment_scale
        * material.diffuse_albedo;
    float3 environment_reflection_direction = reflect(-view, normal);
    float3 environment_specular =
        environment_texture.SampleLevel(
            environment_sampler,
            environment_reflection_direction,
            0.0
        ).rgb
        * param.environment_scale
        * material.specular_f0;

    float3 radiance =
        material.emissive
        + environment_diffuse
        + environment_specular;
    ArrayBuffer light_buffer = ArrayBuffer(param.light_buf_hdl);
    for (uint light_index = 0; light_index < lighting_data.light_count; ++light_index) {
        Moer::GLight light = light_buffer.Load<Moer::GLight>(light_index);
        float visibility = LightVisibility(light, position, normal);
        radiance += EvaluateDirectLight(brdf, light, position) * visibility;
    }
    return max(radiance, 0.0);
}

float3 TraceReflection(float3 origin, float3 direction) {
    RayDesc ray;
    ray.Origin    = origin;
    ray.Direction = direction;
    ray.TMin      = 0.001;
    ray.TMax      = lighting_data.far_clip;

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
        return environment_texture.SampleLevel(
            environment_sampler,
            direction,
            0.0
        ).rgb * param.environment_scale;
    }

    return EvaluateHitRadiance(
        ray,
        instance_id,
        geometry_id,
        primitive_id,
        barycentrics,
        hit_t,
        backface
    );
}

float3 SampleGgxReflection(
    float3 normal,
    float3 view_direction,
    float roughness,
    float2 random_uv
) {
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

float SmithG1Ggx(float NoX, float roughness) {
    float alpha = max(roughness * roughness, 0.001);
    float alpha_squared = alpha * alpha;
    float denominator =
        NoX + sqrt(alpha_squared + (1.0 - alpha_squared) * NoX * NoX);
    return denominator > 1e-6 ? (2.0 * NoX) / denominator : 0.0;
}

float3 PrimarySpecularSampleWeight(
    float3 normal,
    float3 view_direction,
    float3 light_direction,
    float3 base_color,
    float metallic,
    float roughness
) {
    float3 half_vector = normalize(view_direction + light_direction);
    float VoH = saturate(dot(view_direction, half_vector));
    float NoL = saturate(dot(normal, light_direction));
    float3 f0 = lerp(float3(0.04, 0.04, 0.04), base_color, metallic);
    float3 fresnel = f0 + (1.0 - f0) * pow(1.0 - VoH, 5.0);

    // For a GGX VNDF-sampled half vector, f_s * NoL / pdf reduces to
    // F * G2 / G1(V). With separable Smith masking this is F * G1(L).
    return fresnel * SmithG1Ggx(NoL, roughness);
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
        return;
    }

    if (!IsFinite3(normal) || dot(normal, normal) <= 1e-6) {
        rw_accumulation[pixel_position] = 0.0;
        rw_ground_truth[pixel_position] = 0.0;
        rw_ground_truth_preview[pixel_position] = 0.0;
        return;
    }

    bool forced_ground = IsForcedGroundPixel(normal);
    if (!IsReflectiveTrainingPixel(normal, metallic_roughness)) {
        rw_accumulation[pixel_position] = 0.0;
        rw_ground_truth[pixel_position] = 0.0;
        rw_ground_truth_preview[pixel_position] = 0.0;
        return;
    }

    normal = normalize(normal);
    float primary_roughness =
        forced_ground && param.ground_roughness_override >= 0.0
        ? saturate(param.ground_roughness_override)
        : metallic_roughness.y;
    float3 primary_position = WorldPosFromDepth(depth, uv, lighting_data.clip2world);
    float3 view_direction = normalize(lighting_data.camera_position - primary_position);

    float4 accumulation =
        param.reset_accumulation != 0
        ? float4(0.0, 0.0, 0.0, 0.0)
        : rw_accumulation[pixel_position];

    uint pixel_index =
        pixel_position.x + pixel_position.y * output_resolution.x;

    for (uint sample_index = 0; sample_index < param.samples_this_frame; ++sample_index) {
        uint global_sample_index = param.accumulated_spp + sample_index;
        uint rng = Hash(pixel_index ^ Hash(global_sample_index + 1u));
        float2 random_uv = float2(Random01(rng), Random01(rng));
        float3 direction = SampleGgxReflection(
            normal,
            view_direction,
            primary_roughness,
            random_uv
        );
        accumulation.a += 1.0;
        if (!IsFinite3(direction) || dot(direction, normal) <= 0.0) {
            continue;
        }

        float3 sample_radiance = TraceReflection(
            primary_position + normal * 0.002,
            direction
        );
        if (IsFinite3(sample_radiance)) {
            float3 sample_weight = PrimarySpecularSampleWeight(
                normal,
                view_direction,
                direction,
                base_color,
                metallic_roughness.x,
                primary_roughness
            );
            accumulation.rgb += sample_radiance * sample_weight;
        }
    }

    rw_accumulation[pixel_position] = accumulation;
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
