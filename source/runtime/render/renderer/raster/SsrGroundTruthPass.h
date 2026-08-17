#pragma once

#include "scene/camera/Camera.h"
#include "shader/ShaderPipeline.h"
#include "shaderheaders/shared/raster/post_process/ShaderParameters.h"

#include "RasterConfig.h"
#include "RasterResource.h"

#include <algorithm>
#include <cmath>

namespace Moer::Render::Raster {

class SsrGroundTruthPipeline : public ComputePipeline {
public:
    DEFINE_COMPUTE_PIPELINE_CLASS(SsrGroundTruthPipeline);
    DEFINE_SHADER_BUFFER(lighting_data);
    DEFINE_SHADER_TEX(depth_texture);
    DEFINE_SHADER_TEX(normal_texture);
    DEFINE_SHADER_TEX(metal_rough_ao_texture);
    DEFINE_SHADER_TEX(base_color_texture);
    DEFINE_SHADER_TEX(environment_texture);
    DEFINE_SHADER_SAMPLER(environment_sampler);
    DEFINE_SHADER_TEX(rw_accumulation);
    DEFINE_SHADER_TEX(rw_ground_truth);
    DEFINE_SHADER_TEX(rw_ground_truth_preview);
    DEFINE_SHADER_TLAS(tlas);
    DEFINE_SHADER_TEX(rw_environment_accumulation);
    DEFINE_SHADER_BINDLESS_ARRAY(bdls);
    DEFINE_SHADER_CONSTANT_STRUCT(SsrGroundTruthParam, param);
    DEFINE_SHADER_ARGS(
        lighting_data,
        depth_texture,
        normal_texture,
        metal_rough_ao_texture,
        base_color_texture,
        environment_texture,
        environment_sampler,
        rw_accumulation,
        rw_ground_truth,
        rw_ground_truth_preview,
        tlas,
        rw_environment_accumulation,
        bdls,
        param
    );
};

class SsrGroundTruthPass {
public:
    explicit SsrGroundTruthPass(RasterContext& context) {
        pipeline = context.manager.Compute<SsrGroundTruthPipeline>(
            "pipelines/postprocess/lighting_effects/SsrGroundTruth.hlsl"
        );
    }

    void Process(RasterContext& context, RasterConfig& config, const Camera& camera) {
        if (!config.ssr_is_ssr_enabled) {
            config.ssr_gt_generation_requested = false;
            config.ssr_gt_cancel_requested     = false;
            Invalidate(config);
            return;
        }

        if (config.ssr_gt_cancel_requested) {
            config.ssr_gt_cancel_requested = false;
            Invalidate(config);
        }

        if (config.aa_mode == EAaMode::SMAA_T2X) {
            Invalidate(config);
            config.ssr_gt_generation_requested = false;
            return;
        }

        RaytracingSceneRef rt_scene = context.rt_scene();
        if (!rt_scene.IsValid() || !rt_scene->GetTlas().IsValid()) {
            Invalidate(config);
            config.ssr_gt_generation_requested = false;
            return;
        }

        const Matrix4x4f current_view       = camera.GetViewMatrix();
        const Matrix4x4f current_projection = camera.GetProjectionMatrix();
        if (
            reference_view_valid
            && (!MatricesNearlyEqual(reference_view, current_view)
                || !MatricesNearlyEqual(reference_projection, current_projection)
                || std::abs(reference_roughness_threshold - config.ssr_roughness_threshold) > 1e-6f
                || std::abs(reference_metallic_threshold - config.ssr_metallic_threshold) > 1e-6f
                || reference_force_ground != config.ssr_is_force_ground_enable_ssr
                || std::abs(
                    reference_ground_normal_threshold - config.ssr_ground_normal_threshold
                ) > 1e-6f
                || std::abs(
                    reference_ground_roughness_override
                    - config.ssr_dataset_ground_roughness_override
                ) > 1e-6f
                || reference_brdf_multi_scatter != config.shading_brdf_enable_multi_scatter
                || reference_brdf_ndf != static_cast<uint>(config.shading_brdf_NDF_mode)
                || reference_brdf_g != static_cast<uint>(config.shading_brdf_G_mode)
                || reference_brdf_ibl != config.shading_brdf_G_is_ibl
                || reference_max_path_bounces
                    != static_cast<uint>(std::max(config.ssr_gt_max_path_bounces, 1))
                || reference_sky_exposure_enabled != config.skybox_exposure_correct_enabled
                || std::abs(
                    reference_sky_exposure_log10
                    - config.skybox_exposure_correct_factor_log10
                ) > 1e-6f
                || reference_constant_incident_radiance_test
                    != config.ssr_constant_incident_radiance_test
                || reference_radiance_decomposition_test
                    != config.ssr_radiance_decomposition_test)
        ) {
            Invalidate(config);
        }

        if (config.ssr_gt_generation_requested) {
            config.ssr_gt_generation_requested = false;
            config.ssr_gt_accumulated_spp       = 0;
            config.ssr_gt_is_ready              = false;
            config.ssr_gt_is_generating         = true;
            reference_view       = current_view;
            reference_projection = current_projection;
            reference_roughness_threshold = config.ssr_roughness_threshold;
            reference_metallic_threshold  = config.ssr_metallic_threshold;
            reference_force_ground = config.ssr_is_force_ground_enable_ssr;
            reference_ground_normal_threshold = config.ssr_ground_normal_threshold;
            reference_ground_roughness_override =
                config.ssr_dataset_ground_roughness_override;
            reference_brdf_multi_scatter = config.shading_brdf_enable_multi_scatter;
            reference_brdf_ndf = static_cast<uint>(config.shading_brdf_NDF_mode);
            reference_brdf_g = static_cast<uint>(config.shading_brdf_G_mode);
            reference_brdf_ibl = config.shading_brdf_G_is_ibl;
            reference_max_path_bounces =
                static_cast<uint>(std::max(config.ssr_gt_max_path_bounces, 1));
            reference_sky_exposure_enabled = config.skybox_exposure_correct_enabled;
            reference_sky_exposure_log10 = config.skybox_exposure_correct_factor_log10;
            reference_constant_incident_radiance_test =
                config.ssr_constant_incident_radiance_test;
            reference_radiance_decomposition_test =
                config.ssr_radiance_decomposition_test;
            reference_view_valid = true;
        }

        if (!config.ssr_gt_is_generating) {
            return;
        }

        const uint target_spp = static_cast<uint>(std::max(config.ssr_gt_target_spp, 1));
        const uint samples_per_frame =
            static_cast<uint>(std::max(config.ssr_gt_samples_per_frame, 1));
        if (config.ssr_gt_accumulated_spp >= target_spp) {
            config.ssr_gt_accumulated_spp = target_spp;
            config.ssr_gt_is_generating   = false;
            config.ssr_gt_is_ready        = true;
            return;
        }
        const uint samples_this_frame =
            std::min(samples_per_frame, target_spp - config.ssr_gt_accumulated_spp);

        const auto& gpu_scene = context.scene.GetGpuSceneRes();
        float3 environment_scale = float3(1.0f, 1.0f, 1.0f);
        if (
            config.skybox_exposure_correct_enabled
            && context.scene.GetMainDirectionalLightEntity() != entt::null
        ) {
            const auto directional_light = context.scene.GetMainDirectionalLight();
            environment_scale =
                directional_light.color
                * directional_light.intensity
                * std::pow(10.0f, config.skybox_exposure_correct_factor_log10);
        }

        SsrGroundTruthParam param{};
        param.light_buf_hdl            = gpu_scene.light_buf.hdl;
        param.samples_this_frame       = samples_this_frame;
        param.accumulated_spp          = config.ssr_gt_accumulated_spp;
        param.reset_accumulation       = config.ssr_gt_accumulated_spp == 0 ? 1u : 0u;
        param.roughness_threshold      = config.ssr_roughness_threshold;
        param.metallic_threshold       = config.ssr_metallic_threshold;
        param.force_ground_enable_ssr  = config.ssr_is_force_ground_enable_ssr ? 1u : 0u;
        param.preview_exposure         = config.ssr_gt_preview_exposure;
        param.environment_scale        = environment_scale;
        param.ground_roughness_override = config.ssr_dataset_ground_roughness_override;
        param.ground_normal_threshold =
            std::clamp(config.ssr_ground_normal_threshold, 0.0f, 1.0f);
        param.max_path_bounces =
            static_cast<uint>(std::max(config.ssr_gt_max_path_bounces, 1));
        // Keep all bindless geometry handles together in push constants. This
        // avoids matrix/scalar cbuffer packing ambiguity in secondary-ray decode.
        param.rt_instance_buf_hdl        = gpu_scene.rt_instance_buf.hdl;
        param.rt_primitive_table_buf_hdl = gpu_scene.rt_primitive_table_buf.hdl;
        param.position_buf_hdl           = gpu_scene.position_buf.hdl;
        param.packed_normal_buf_hdl      = gpu_scene.packed_normal_buf.hdl;
        param.packed_tangent_buf_hdl     = gpu_scene.packed_tangent_buf.hdl;
        param.texcoord0_buf_hdl          = gpu_scene.texcoord0_buf.hdl;
        param.index_buf_hdl              = gpu_scene.index_buf.hdl;
        param.primitive_buf_hdl          = gpu_scene.primitive_buf.hdl;
        param.material_buf_hdl           = gpu_scene.material_buf.hdl;
        param.constant_incident_radiance_test =
            config.ssr_constant_incident_radiance_test ? 1u : 0u;
        param.radiance_decomposition_test =
            config.ssr_radiance_decomposition_test ? 1u : 0u;

        const uint2 resolution = uint2(context.textures.ssr_ground_truth.GetSize());
        context.cmd_list
            .Compute(
                pipeline,
                context.lighting_data_buffer.buf,
                context.textures.depth_nearest_sampler.tex->GetView(),
                context.textures.normal.tex,
                context.textures.metal_rough_ao.tex,
                context.textures.base_color.tex,
                context.textures.cubemap_tex.tex,
                Sampler(SF_LINEAR, SAM_REPEAT),
                context.textures.ssr_ground_truth_accumulation.tex,
                context.textures.ssr_ground_truth.tex,
                context.textures.ssr_ground_truth_preview.tex,
                rt_scene->GetTlas(),
                context.textures.ssr_gt_environment_accumulation.tex,
                context.bdls,
                param
            )
            .Dispatch(
                uint3((resolution.x + 7u) / 8u, (resolution.y + 7u) / 8u, 1u),
                "SSR Ground Truth Accumulation"
            );

        config.ssr_gt_accumulated_spp += samples_this_frame;
        if (config.ssr_gt_accumulated_spp >= target_spp) {
            config.ssr_gt_accumulated_spp = target_spp;
            config.ssr_gt_is_generating   = false;
            config.ssr_gt_is_ready        = true;
        }
    }

    void Invalidate(RasterConfig& config) {
        config.ssr_gt_accumulated_spp = 0;
        config.ssr_gt_is_generating   = false;
        config.ssr_gt_is_ready        = false;
        reference_view_valid          = false;
    }

private:
    static bool MatricesNearlyEqual(const Matrix4x4f& lhs, const Matrix4x4f& rhs) {
        for (uint i = 0; i < 16; ++i) {
            if (std::abs(lhs.e[i] - rhs.e[i]) > 1e-6f) {
                return false;
            }
        }
        return true;
    }

    SsrGroundTruthPipeline pipeline;
    Matrix4x4f             reference_view       = Matrix4x4f::Identity();
    Matrix4x4f             reference_projection = Matrix4x4f::Identity();
    float                  reference_roughness_threshold = 0.0f;
    float                  reference_metallic_threshold  = 0.0f;
    bool                   reference_force_ground        = false;
    float                  reference_ground_normal_threshold = 0.9f;
    float                  reference_ground_roughness_override = -1.0f;
    bool                   reference_brdf_multi_scatter  = false;
    uint                   reference_brdf_ndf            = 0;
    uint                   reference_brdf_g              = 0;
    bool                   reference_brdf_ibl            = false;
    uint                   reference_max_path_bounces    = 1;
    bool                   reference_sky_exposure_enabled = false;
    float                  reference_sky_exposure_log10   = 0.0f;
    bool                   reference_constant_incident_radiance_test = false;
    bool                   reference_radiance_decomposition_test = false;
    bool                   reference_view_valid = false;
};

} // namespace Moer::Render::Raster
