#pragma once

#include "math/Function.h"
#include "scene/camera/Camera.h"
#include "shader/ShaderPipeline.h"
#include "shaderheaders/shared/raster/post_process/ShaderParameters.h"

#include "RasterConfig.h"
#include "RasterResource.h"
#include "RasterTool.h"

#include <cmath>

namespace Moer::Render::Raster {

class SsrPipeline : public RasterPipeline {
public:
    DEFINE_RASTER_PIPELINE_CLASS(SsrPipeline);
    DEFINE_SHADER_TEX(base_color_texture);
    DEFINE_SHADER_TEX(ground_truth_texture);
    DEFINE_SHADER_TEX(accumulated_radiance_texture);
    DEFINE_SHADER_TEX(hiz_texture);
    DEFINE_SHADER_CONSTANT_STRUCT(SsrPipelineBindlessParam, param);
    DEFINE_SHADER_BINDLESS_ARRAY(bdls);
    DEFINE_SHADER_ARGS(
        base_color_texture,
        ground_truth_texture,
        accumulated_radiance_texture,
        hiz_texture,
        bdls,
        param
    );
};

class SsrDebugAccumulationPipeline : public ComputePipeline {
public:
    DEFINE_COMPUTE_PIPELINE_CLASS(SsrDebugAccumulationPipeline);
    DEFINE_SHADER_TEX(current_radiance_texture);
    DEFINE_SHADER_TEX(rw_accumulation_texture);
    DEFINE_SHADER_CONSTANT_STRUCT(SsrDebugAccumulationParam, param);
    DEFINE_SHADER_ARGS(current_radiance_texture, rw_accumulation_texture, param);
};

class SsrRadianceDiagnosticPipeline : public ComputePipeline {
public:
    DEFINE_COMPUTE_PIPELINE_CLASS(SsrRadianceDiagnosticPipeline);
    DEFINE_SHADER_BUFFER(lighting_data);
    DEFINE_SHADER_TEX(rw_incident_radiance);
    DEFINE_SHADER_TEX(rw_primary_weight);
    DEFINE_SHADER_TEX(rw_hit_direct);
    DEFINE_SHADER_TEX(rw_primary_rt);
    DEFINE_SHADER_TLAS(tlas);
    DEFINE_SHADER_BINDLESS_ARRAY(bdls);
    DEFINE_SHADER_CONSTANT_STRUCT(SsrRadianceDiagnosticParam, param);
    DEFINE_SHADER_ARGS(
        lighting_data,
        rw_incident_radiance,
        rw_primary_weight,
        rw_hit_direct,
        rw_primary_rt,
        tlas,
        bdls,
        param
    );
};

class SsrRayReusePipeline : public ComputePipeline {
public:
    DEFINE_COMPUTE_PIPELINE_CLASS(SsrRayReusePipeline);
    DEFINE_SHADER_BUFFER(matrices);
    DEFINE_SHADER_TEX(current_radiance_texture);
    DEFINE_SHADER_TEX(current_lobe_texture);
    DEFINE_SHADER_TEX(depth_texture);
    DEFINE_SHADER_TEX(normal_texture);
    DEFINE_SHADER_TEX(metal_rough_ao_texture);
    DEFINE_SHADER_TEX(previous_reuse_texture);
    DEFINE_SHADER_TEX(previous_geometry_texture);
    DEFINE_SHADER_TEX(rw_reuse_texture);
    DEFINE_SHADER_TEX(rw_geometry_texture);
    DEFINE_SHADER_CONSTANT_STRUCT(SsrReuseParam, param);
    DEFINE_SHADER_ARGS(
        matrices,
        current_radiance_texture,
        current_lobe_texture,
        depth_texture,
        normal_texture,
        metal_rough_ao_texture,
        previous_reuse_texture,
        previous_geometry_texture,
        rw_reuse_texture,
        rw_geometry_texture,
        param
    );
};

class SsrReuseCompositePipeline : public RasterPipeline {
public:
    DEFINE_RASTER_PIPELINE_CLASS(SsrReuseCompositePipeline);
    DEFINE_SHADER_TEX(input_color_texture);
    DEFINE_SHADER_TEX(reused_radiance_texture);
    DEFINE_SHADER_CONSTANT_STRUCT(SsrReuseCompositeParam, param);
    DEFINE_SHADER_ARGS(input_color_texture, reused_radiance_texture, param);
};

class SsrTemporalReprojectionPipeline : public RasterPipeline {
public:
    DEFINE_RASTER_PIPELINE_CLASS(SsrTemporalReprojectionPipeline);
    DEFINE_SHADER_BUFFER(temporal_matrices);
    DEFINE_SHADER_BINDLESS_ARRAY(bdls);
    DEFINE_SHADER_CONSTANT_STRUCT(SsrTemporalReprojectionParam, param);
    DEFINE_SHADER_ARGS(temporal_matrices, bdls, param);
};

/**
 * MARK: SSR Pass
 * 
 * GUI Help:
 *   You can set `Roughness Threshold` and `Metallic Threshold` to control which material will be reflected.
 *   If you want all materials to be reflected, set `Roughness Threshold` to 0.0 and `Metallic Threshold` to 1.0.
 *   `Force Ground Enable SSR` will force the ground to be reflected, which is useful for testing.
 *   TODO: move the above text to gui
 * 
 * TODO: performance optimization
 * TODO: fix some artifacts (jitter)
 */
class SsrPass {
public:
    SsrPass(RasterContext& context) {
        ssr_debug_accumulation_pipeline =
            context.manager.Compute<SsrDebugAccumulationPipeline>(
                "pipelines/postprocess/lighting_effects/SsrDebugAccumulation.hlsl"
            );
        ssr_radiance_diagnostic_pipeline =
            context.manager.Compute<SsrRadianceDiagnosticPipeline>(
                "pipelines/postprocess/lighting_effects/SsrRadianceDiagnostic.hlsl"
            );
        ssr_ray_reuse_pipeline = context.manager.Compute<SsrRayReusePipeline>(
            "pipelines/postprocess/lighting_effects/SsrRayReuse.hlsl"
        );
        {
            GfxPsoCreateInfo pso_full_screen_info(
                RHIRasterizeInfo::Preset(),
                {},
                {RHIColorAttachmentInfo::Preset(
                    context.textures.ssr_reuse_output.tex->GetFormat()
                )}
            );
            ssr_reuse_composite_pipeline =
                context.manager.Raster()
                    .Vertex("core/utils/FullScreenQuad.hlsl")
                    .Pixel("pipelines/postprocess/lighting_effects/SsrReuseComposite.hlsl")
                    .Build<SsrReuseCompositePipeline>(std::move(pso_full_screen_info));
        }
        {
            GfxPsoCreateInfo pso_full_screen_info(
                RHIRasterizeInfo::Preset(),
                {},
                {RHIColorAttachmentInfo::Preset(context.textures.ssr_output.tex->GetFormat()),
                 RHIColorAttachmentInfo::Preset(context.textures.ssr_radiance.tex->GetFormat()),
                 RHIColorAttachmentInfo::Preset(context.textures.ssr_hit_data.tex->GetFormat()),
                 RHIColorAttachmentInfo::Preset(context.textures.ssr_lobe.tex->GetFormat())}
            );

            ssr_pipeline = context.manager.Raster()
                               .Vertex("core/utils/FullScreenQuad.hlsl")
                               .Pixel("pipelines/postprocess/lighting_effects/Ssr.hlsl")
                               .Build<SsrPipeline>(std::move(pso_full_screen_info));
        }
        {
            GfxPsoCreateInfo pso_full_screen_info(
                RHIRasterizeInfo::Preset(),
                {},
                {RHIColorAttachmentInfo::Preset(context.textures.ssr_history_glossy.tex->GetFormat()),
                 RHIColorAttachmentInfo::Preset(context.textures.ssr_history_geometry.tex->GetFormat()),
                 RHIColorAttachmentInfo::Preset(context.textures.ssr_history_radiance_0.tex->GetFormat()),
                 RHIColorAttachmentInfo::Preset(context.textures.ssr_reprojection_glossy.tex->GetFormat()),
                 RHIColorAttachmentInfo::Preset(context.textures.ssr_reprojection_geometry.tex->GetFormat())}
            );

            ssr_temporal_pipeline =
                context.manager.Raster()
                    .Vertex("core/utils/FullScreenQuad.hlsl")
                    .Pixel("pipelines/postprocess/lighting_effects/SsrTemporalReprojection.hlsl")
                    .Build<SsrTemporalReprojectionPipeline>(std::move(pso_full_screen_info));
        }

        temporal_matrix_buffer = context.device.CreateBuffer<byte>(
            "SSR Temporal Matrices",
            sizeof(SsrTemporalMatrixData),
            EBufferUsageFlags::CONSTANT_BUFFER | EBufferUsageFlags::TRANSFER_DST
        );
        reuse_matrix_buffer = context.device.CreateBuffer<byte>(
            "SSR Reuse Matrices",
            sizeof(SsrReuseMatrixData),
            EBufferUsageFlags::CONSTANT_BUFFER | EBufferUsageFlags::TRANSFER_DST
        );
    }

    TextureWithHandle Process(
        RasterContext&      context,
        RasterConfig&       ui_config,
        const Camera&       camera,
        TextureWithHandle   input_image,
        uint                stochastic_seed,
        TextureWithHandle   external_recurrent_history,
        bool                external_recurrent_history_valid
    ) {
        if (
            radiance_test_state_valid
            && constant_incident_radiance_test
                != ui_config.ssr_constant_incident_radiance_test
        ) {
            InvalidateHistory();
        }
        constant_incident_radiance_test =
            ui_config.ssr_constant_incident_radiance_test;
        radiance_test_state_valid = true;

        UpdateDebugAccumulationState(ui_config, camera);

        SsrPipelineBindlessParam param{};
        param.clip2world                     = Transpose(camera.GetViewProjectionMatrixInv());
        param.world2clip                     = Transpose(camera.GetViewProjectionMatrix());
        param.camera_position                = camera.GetPosition();
        param.near_clip                      = camera.GetNearClip();
        param.resolution                     = float2(context.textures.ssr_output.GetSize());
        param.far_clip                       = camera.GetFarClip();
        param.ssr_roughness_threshold        = ui_config.ssr_roughness_threshold;
        param.ssr_metallic_threshold         = ui_config.ssr_metallic_threshold;
        param.ssr_step_base                  = ui_config.ssr_step_base;
        param.ssr_sample_count               = ui_config.ssr_sample_count;
        param.ssr_is_enable_jitter           = ui_config.ssr_is_enable_jitter;
        param.ssr_stochastic_seed =
            ui_config.ssr_is_stochastic_glossy_enabled ? stochastic_seed : 0u;
        param.ssr_is_force_ground_enable_ssr = ui_config.ssr_is_force_ground_enable_ssr;
        param.ssr_is_ssr_enabled             = ui_config.ssr_is_ssr_enabled ? 1u : 0u;
        param.ssr_composite_flags            = ui_config.ssr_is_composite_enabled ? 1u : 0u;
        if (
            ui_config.ssr_is_composite_enabled
            && ui_config.ssr_is_ground_truth_composite_enabled
            && ui_config.ssr_gt_is_ready
        ) {
            param.ssr_composite_flags |= 2u;
        }
        if (
            ui_config.ssr_is_composite_enabled
            && ui_config.ssr_is_debug_accumulation_enabled
            && ui_config.ssr_debug_accumulated_frames > 0
        ) {
            param.ssr_composite_flags |= 4u;
        }
        param.ssr_debug_view                 = static_cast<uint>(ui_config.ssr_debug_view);
        param.ssr_ground_roughness_override  = ui_config.ssr_dataset_ground_roughness_override;
        param.ssr_display_intensity          = Max(ui_config.ssr_display_intensity, 0.0f);
        param.color_tex                      = input_image.hdl;
        param.normal_tex                     = context.textures.normal.hdl;
        param.depth_tex                      = context.textures.depth_linear_sampler.hdl;
        param.gbuffer_metal_rough_ao         = context.textures.metal_rough_ao.hdl;
        param.ssr_is_hiz_enabled             = ui_config.ssr_is_hiz_enabled ? 1u : 0u;
        param.ssr_hiz_mip_count              = context.textures.ssr_hiz.tex != nullptr
            ? context.textures.ssr_hiz.tex->GetNumMips()
            : 0u;
        param.ssr_hiz_max_mip                = static_cast<uint>(Max(ui_config.ssr_hiz_max_mip, 0));
        param.ssr_ground_normal_threshold    = Clamp(ui_config.ssr_ground_normal_threshold, 0.0f, 1.0f);
        param.ssr_constant_incident_radiance_test =
            ui_config.ssr_constant_incident_radiance_test ? 1u : 0u;

        context.cmd_list.Gfx(
            ssr_pipeline,
            context.textures.base_color.tex,
            context.textures.ssr_ground_truth.tex,
            context.textures.ssr_debug_accumulation.tex,
            context.textures.ssr_hiz.tex,
            context.bdls,
            param
        )
            .Draw(
                "SSR Pass",
                context.textures.ssr_output.GetRect2D(),
                std::move(RasterTool::GetFullScreenDrawDatas()),
                ColorAttachment(context.textures.ssr_output.tex),
                ColorAttachment(context.textures.ssr_radiance.tex),
                ColorAttachment(context.textures.ssr_hit_data.tex),
                ColorAttachment(context.textures.ssr_lobe.tex)
            );

        ProcessRadianceDiagnostic(context, ui_config, camera, input_image, stochastic_seed);
        ProcessDebugAccumulation(context, ui_config);
        TextureWithHandle reused_radiance = ProcessRayReuse(context, ui_config, camera);
        ProcessTemporalReprojection(
            context,
            ui_config,
            camera,
            external_recurrent_history,
            external_recurrent_history_valid
        );
        if (
            reused_radiance.tex != nullptr
            && ui_config.ssr_is_composite_enabled
            && !(ui_config.ssr_is_ground_truth_composite_enabled && ui_config.ssr_gt_is_ready)
            && !(
                ui_config.ssr_is_debug_accumulation_enabled
                && ui_config.ssr_debug_accumulated_frames > 0
            )
            && ui_config.ssr_debug_view == ESsrDebugView::NONE
        ) {
            SsrReuseCompositeParam composite_param{};
            composite_param.display_intensity = Max(ui_config.ssr_display_intensity, 0.0f);
            context.cmd_list
                .Gfx(
                    ssr_reuse_composite_pipeline,
                    input_image.tex,
                    reused_radiance.tex,
                    composite_param
                )
                .Draw(
                    "SSR Reused Composite",
                    context.textures.ssr_reuse_output.GetRect2D(),
                    std::move(RasterTool::GetFullScreenDrawDatas()),
                    ColorAttachment(context.textures.ssr_reuse_output.tex)
                );
            return context.textures.ssr_reuse_output;
        }
        return context.textures.ssr_output;
    }

    void InvalidateHistory() {
        temporal_history_valid = false;
        last_temporal_output_valid = false;
        InvalidateDebugAccumulation();
        InvalidateRayReuse();
    }

    void InvalidateDebugAccumulation() {
        debug_accumulation_reference_valid = false;
        debug_accumulation_invalidated     = true;
    }

    void InvalidateRayReuse() {
        reuse_history_valid = false;
        reuse_invalidated   = true;
    }

    bool HasValidTemporalOutput() const {
        return last_temporal_output_valid;
    }

private:
    void ProcessRadianceDiagnostic(
        RasterContext& context,
        const RasterConfig& config,
        const Camera& camera,
        TextureWithHandle input_image,
        uint stochastic_seed
    ) {
        if (!config.ssr_radiance_decomposition_test) {
            return;
        }
        RaytracingSceneRef rt_scene = context.rt_scene();
        if (!rt_scene.IsValid() || !rt_scene->GetTlas().IsValid()) {
            return;
        }

        SsrRadianceDiagnosticParam param{};
        param.clip2world = Transpose(camera.GetViewProjectionMatrixInv());
        param.camera_position = camera.GetPosition();
        param.stochastic_seed = config.ssr_is_stochastic_glossy_enabled ? stochastic_seed : 0u;
        param.color_tex = input_image.hdl;
        param.base_color_tex = context.textures.base_color.hdl;
        param.normal_tex = context.textures.normal.hdl;
        param.depth_tex = context.textures.depth_linear_sampler.hdl;
        param.metal_rough_tex = context.textures.metal_rough_ao.hdl;
        param.hit_data_tex = context.textures.ssr_hit_data.hdl;
        param.radiance_tex = context.textures.ssr_radiance.hdl;
        param.light_buf_hdl = context.scene.GetGpuSceneRes().light_buf.hdl;
        param.force_ground_enable_ssr = config.ssr_is_force_ground_enable_ssr ? 1u : 0u;
        param.ground_normal_threshold = Clamp(config.ssr_ground_normal_threshold, 0.0f, 1.0f);
        param.ground_roughness_override = config.ssr_dataset_ground_roughness_override;

        context.cmd_list
            .Compute(
                ssr_radiance_diagnostic_pipeline,
                context.lighting_data_buffer.buf,
                context.textures.ssr_diagnostic_incident.tex,
                context.textures.ssr_diagnostic_primary_weight.tex,
                context.textures.ssr_diagnostic_hit_direct.tex,
                context.textures.ssr_diagnostic_primary_rt.tex,
                rt_scene->GetTlas(),
                context.bdls,
                param
            )
            .Dispatch(
                uint3(
                    (context.textures.ssr_radiance.GetSize().x + 7u) / 8u,
                    (context.textures.ssr_radiance.GetSize().y + 7u) / 8u,
                    1u
                ),
                "SSR Radiance Decomposition"
            );
    }

    TextureWithHandle ProcessRayReuse(
        RasterContext& context,
        RasterConfig&  config,
        const Camera&  camera
    ) {
        const bool reuse_enabled =
            config.ssr_is_ssr_enabled
            && config.ssr_is_stochastic_glossy_enabled
            && (config.ssr_is_spatial_reuse_enabled || config.ssr_is_temporal_reuse_enabled)
            && !config.ssr_sequence_is_capturing;
        if (
            reuse_settings_valid
            && (reuse_spatial_enabled != config.ssr_is_spatial_reuse_enabled
                || reuse_temporal_enabled != config.ssr_is_temporal_reuse_enabled
                || reuse_spatial_radius != config.ssr_reuse_spatial_radius
                || reuse_max_history != config.ssr_reuse_max_history
                || std::abs(reuse_depth_threshold - config.ssr_reuse_depth_threshold) > 1e-6f
                || std::abs(reuse_normal_threshold - config.ssr_reuse_normal_threshold) > 1e-6f
                || std::abs(
                    reuse_roughness_threshold - config.ssr_reuse_roughness_threshold
                ) > 1e-6f
                || reuse_hiz_enabled != config.ssr_is_hiz_enabled
                || reuse_hiz_max_mip != config.ssr_hiz_max_mip
                || reuse_ray_march_steps != config.ssr_sample_count
                || reuse_jitter_enabled != config.ssr_is_enable_jitter
                || reuse_force_ground != config.ssr_is_force_ground_enable_ssr
                || std::abs(
                    reuse_ground_normal_threshold - config.ssr_ground_normal_threshold
                ) > 1e-6f
                || std::abs(reuse_step_base - config.ssr_step_base) > 1e-6f
                || std::abs(
                    reuse_trace_roughness_threshold - config.ssr_roughness_threshold
                ) > 1e-6f
                || std::abs(
                    reuse_trace_metallic_threshold - config.ssr_metallic_threshold
                ) > 1e-6f
                || std::abs(
                    reuse_ground_roughness_override
                    - config.ssr_dataset_ground_roughness_override
                ) > 1e-6f
                || reuse_constant_incident_radiance_test
                    != config.ssr_constant_incident_radiance_test)
        ) {
            reuse_invalidated = true;
        }
        if (config.ssr_reuse_reset_requested) {
            config.ssr_reuse_reset_requested = false;
            reuse_invalidated = true;
        }
        if (!reuse_enabled || reuse_invalidated) {
            reuse_history_valid = false;
            reuse_invalidated = false;
            reuse_write_index = 0;
            config.ssr_reuse_history_frames = 0;
        }
        if (!reuse_enabled) {
            reuse_settings_valid = false;
            return {};
        }

        reuse_spatial_enabled = config.ssr_is_spatial_reuse_enabled;
        reuse_temporal_enabled = config.ssr_is_temporal_reuse_enabled;
        reuse_spatial_radius = config.ssr_reuse_spatial_radius;
        reuse_max_history = config.ssr_reuse_max_history;
        reuse_depth_threshold = config.ssr_reuse_depth_threshold;
        reuse_normal_threshold = config.ssr_reuse_normal_threshold;
        reuse_roughness_threshold = config.ssr_reuse_roughness_threshold;
        reuse_hiz_enabled = config.ssr_is_hiz_enabled;
        reuse_hiz_max_mip = config.ssr_hiz_max_mip;
        reuse_ray_march_steps = config.ssr_sample_count;
        reuse_jitter_enabled = config.ssr_is_enable_jitter;
        reuse_force_ground = config.ssr_is_force_ground_enable_ssr;
        reuse_ground_normal_threshold = config.ssr_ground_normal_threshold;
        reuse_step_base = config.ssr_step_base;
        reuse_trace_roughness_threshold = config.ssr_roughness_threshold;
        reuse_trace_metallic_threshold = config.ssr_metallic_threshold;
        reuse_ground_roughness_override = config.ssr_dataset_ground_roughness_override;
        reuse_constant_incident_radiance_test =
            config.ssr_constant_incident_radiance_test;
        reuse_settings_valid = true;

        TextureWithHandle previous_reuse = reuse_write_index == 0
            ? context.textures.ssr_reuse_radiance_1
            : context.textures.ssr_reuse_radiance_0;
        TextureWithHandle current_reuse = reuse_write_index == 0
            ? context.textures.ssr_reuse_radiance_0
            : context.textures.ssr_reuse_radiance_1;
        TextureWithHandle previous_geometry = reuse_write_index == 0
            ? context.textures.ssr_reuse_geometry_1
            : context.textures.ssr_reuse_geometry_0;
        TextureWithHandle current_geometry = reuse_write_index == 0
            ? context.textures.ssr_reuse_geometry_0
            : context.textures.ssr_reuse_geometry_1;

        reuse_matrix_data.clip2world = Transpose(camera.GetViewProjectionMatrixInv());
        reuse_matrix_data.previous_world2clip = Transpose(reuse_previous_view_projection);
        context.cmd_list.CopyFrom(
            std::span<byte>(
                reinterpret_cast<byte*>(&reuse_matrix_data),
                sizeof(reuse_matrix_data)
            ),
            reuse_matrix_buffer->GetView(),
            "Upload SSR Reuse Matrices"
        );

        SsrReuseParam param{};
        param.resolution = uint2(context.textures.ssr_radiance.GetSize());
        param.history_valid = reuse_history_valid ? 1u : 0u;
        param.spatial_enabled = config.ssr_is_spatial_reuse_enabled ? 1u : 0u;
        param.temporal_enabled = config.ssr_is_temporal_reuse_enabled ? 1u : 0u;
        param.spatial_radius = static_cast<uint>(Clamp(config.ssr_reuse_spatial_radius, 0, 2));
        param.max_history = static_cast<uint>(Max(config.ssr_reuse_max_history, 1));
        param.depth_threshold = Max(config.ssr_reuse_depth_threshold, 1e-6f);
        param.normal_threshold = Clamp(config.ssr_reuse_normal_threshold, 0.0f, 1.0f);
        param.roughness_threshold = Max(config.ssr_reuse_roughness_threshold, 1e-6f);

        context.cmd_list
            .Compute(
                ssr_ray_reuse_pipeline,
                reuse_matrix_buffer,
                context.textures.ssr_radiance.tex,
                context.textures.ssr_lobe.tex,
                context.textures.depth_nearest_sampler.tex->GetView(),
                context.textures.normal.tex,
                context.textures.metal_rough_ao.tex,
                previous_reuse.tex,
                previous_geometry.tex,
                current_reuse.tex,
                current_geometry.tex,
                param
            )
            .Dispatch(
                uint3((param.resolution.x + 7u) / 8u, (param.resolution.y + 7u) / 8u, 1u),
                "SSR Spatial Temporal Ray Reuse"
            );

        reuse_previous_view_projection = camera.GetViewProjectionMatrix();
        reuse_history_valid = true;
        reuse_write_index ^= 1u;
        ++config.ssr_reuse_history_frames;
        return current_reuse;
    }

    static bool MatricesNearlyEqual(const Matrix4x4f& lhs, const Matrix4x4f& rhs) {
        for (uint i = 0; i < 16; ++i) {
            if (std::abs(lhs.e[i] - rhs.e[i]) > 1e-6f) {
                return false;
            }
        }
        return true;
    }

    void UpdateDebugAccumulationState(RasterConfig& config, const Camera& camera) {
        bool can_accumulate =
            config.ssr_is_ssr_enabled
            && config.ssr_is_stochastic_glossy_enabled
            && config.ssr_is_debug_accumulation_enabled
            && config.aa_mode != EAaMode::SMAA_T2X
            && !config.ssr_sequence_is_capturing;

        if (config.ssr_debug_accumulation_reset_requested) {
            config.ssr_debug_accumulation_reset_requested = false;
            debug_accumulation_invalidated = true;
        }

        const Matrix4x4f current_view       = camera.GetViewMatrix();
        const Matrix4x4f current_projection = camera.GetProjectionMatrix();
        if (
            debug_accumulation_reference_valid
            && (!MatricesNearlyEqual(debug_accumulation_view, current_view)
                || !MatricesNearlyEqual(debug_accumulation_projection, current_projection)
                || debug_accumulation_sample_count != config.ssr_sample_count
                || debug_accumulation_jitter != config.ssr_is_enable_jitter
                || debug_accumulation_hiz_enabled != config.ssr_is_hiz_enabled
                || debug_accumulation_hiz_max_mip != config.ssr_hiz_max_mip
                || debug_accumulation_seed != config.ssr_stochastic_seed
                || debug_accumulation_force_ground != config.ssr_is_force_ground_enable_ssr
                || std::abs(
                    debug_accumulation_ground_normal_threshold
                    - config.ssr_ground_normal_threshold
                ) > 1e-6f
                || std::abs(
                    debug_accumulation_roughness_threshold
                    - config.ssr_roughness_threshold
                ) > 1e-6f
                || std::abs(
                    debug_accumulation_metallic_threshold
                    - config.ssr_metallic_threshold
                ) > 1e-6f
                || std::abs(debug_accumulation_step_base - config.ssr_step_base) > 1e-6f
                || std::abs(
                    debug_accumulation_ground_roughness_override
                    - config.ssr_dataset_ground_roughness_override
                ) > 1e-6f
                || debug_accumulation_constant_incident_radiance_test
                    != config.ssr_constant_incident_radiance_test)
        ) {
            debug_accumulation_invalidated = true;
        }

        if (!can_accumulate || debug_accumulation_invalidated) {
            config.ssr_debug_accumulated_frames = 0;
            debug_accumulation_reference_valid  = false;
            debug_accumulation_invalidated      = false;
        }

        if (!can_accumulate || debug_accumulation_reference_valid) {
            return;
        }

        debug_accumulation_view       = current_view;
        debug_accumulation_projection = current_projection;
        debug_accumulation_sample_count = config.ssr_sample_count;
        debug_accumulation_jitter       = config.ssr_is_enable_jitter;
        debug_accumulation_hiz_enabled  = config.ssr_is_hiz_enabled;
        debug_accumulation_hiz_max_mip  = config.ssr_hiz_max_mip;
        debug_accumulation_seed         = config.ssr_stochastic_seed;
        debug_accumulation_force_ground = config.ssr_is_force_ground_enable_ssr;
        debug_accumulation_ground_normal_threshold = config.ssr_ground_normal_threshold;
        debug_accumulation_roughness_threshold = config.ssr_roughness_threshold;
        debug_accumulation_metallic_threshold  = config.ssr_metallic_threshold;
        debug_accumulation_step_base            = config.ssr_step_base;
        debug_accumulation_ground_roughness_override =
            config.ssr_dataset_ground_roughness_override;
        debug_accumulation_constant_incident_radiance_test =
            config.ssr_constant_incident_radiance_test;
        debug_accumulation_reference_valid = true;
    }

    void ProcessDebugAccumulation(RasterContext& context, RasterConfig& config) {
        if (
            !debug_accumulation_reference_valid
            || config.ssr_debug_accumulated_frames
                >= static_cast<uint>(Max(config.ssr_debug_accumulation_target_frames, 1))
        ) {
            return;
        }

        SsrDebugAccumulationParam accumulation_param{};
        accumulation_param.accumulated_frames = config.ssr_debug_accumulated_frames;
        const uint2 resolution = uint2(context.textures.ssr_debug_accumulation.GetSize());
        context.cmd_list
            .Compute(
                ssr_debug_accumulation_pipeline,
                context.textures.ssr_radiance.tex,
                context.textures.ssr_debug_accumulation.tex,
                accumulation_param
            )
            .Dispatch(
                uint3((resolution.x + 7u) / 8u, (resolution.y + 7u) / 8u, 1u),
                "SSR 1spp Debug Accumulation"
            );

        ++config.ssr_debug_accumulated_frames;
    }

    void ProcessTemporalReprojection(
        RasterContext&      context,
        const RasterConfig& ui_config,
        const Camera&       camera,
        TextureWithHandle   external_recurrent_history,
        bool                external_recurrent_history_valid
    ) {
        TextureWithHandle history_read =
            history_write_index == 0
            ? context.textures.ssr_history_radiance_1
            : context.textures.ssr_history_radiance_0;
        TextureWithHandle history_write =
            history_write_index == 0
            ? context.textures.ssr_history_radiance_0
            : context.textures.ssr_history_radiance_1;
        const bool use_external_history = external_recurrent_history.tex != nullptr;
        TextureWithHandle recurrent_history = use_external_history
            ? external_recurrent_history
            : history_read;

        temporal_matrix_data.clip2world =
            Transpose(camera.GetViewProjectionMatrixInv());
        temporal_matrix_data.previous_world2clip =
            Transpose(previous_view_projection);
        context.cmd_list.CopyFrom(
            std::span<byte>(
                reinterpret_cast<byte*>(&temporal_matrix_data),
                sizeof(temporal_matrix_data)
            ),
            temporal_matrix_buffer->GetView(),
            "Upload SSR Temporal Matrices"
        );

        SsrTemporalReprojectionParam temporal_param{};
        temporal_param.current_radiance_tex =
            context.textures.ssr_radiance.hdl;
        temporal_param.current_hit_data_tex =
            context.textures.ssr_hit_data.hdl;
        temporal_param.current_lobe_tex =
            context.textures.ssr_lobe.hdl;
        temporal_param.history_radiance_tex = recurrent_history.hdl;
        temporal_param.depth_tex =
            context.textures.depth_linear_sampler.hdl;
        temporal_param.normal_tex = context.textures.normal.hdl;
        last_temporal_output_valid = ui_config.ssr_is_ssr_enabled && (
            use_external_history
                ? external_recurrent_history_valid
                : temporal_history_valid
        );
        temporal_param.history_valid =
            last_temporal_output_valid ? 1u : 0u;

        context.cmd_list
            .Gfx(
                ssr_temporal_pipeline,
                temporal_matrix_buffer,
                context.bdls,
                temporal_param
            )
            .Draw(
                "SSR Temporal Reprojection Pass",
                context.textures.ssr_history_glossy.GetRect2D(),
                std::move(RasterTool::GetFullScreenDrawDatas()),
                ColorAttachment(context.textures.ssr_history_glossy.tex),
                ColorAttachment(context.textures.ssr_history_geometry.tex),
                ColorAttachment(history_write.tex),
                ColorAttachment(context.textures.ssr_reprojection_glossy.tex),
                ColorAttachment(context.textures.ssr_reprojection_geometry.tex)
            );

        previous_view_projection = camera.GetViewProjectionMatrix();
        temporal_history_valid = ui_config.ssr_is_ssr_enabled;
        history_write_index ^= 1u;
    }

    SsrPipeline                      ssr_pipeline;
    SsrDebugAccumulationPipeline     ssr_debug_accumulation_pipeline;
    SsrRadianceDiagnosticPipeline    ssr_radiance_diagnostic_pipeline;
    SsrRayReusePipeline              ssr_ray_reuse_pipeline;
    SsrReuseCompositePipeline        ssr_reuse_composite_pipeline;
    SsrTemporalReprojectionPipeline  ssr_temporal_pipeline;
    BufferRef                       temporal_matrix_buffer;
    BufferRef                       reuse_matrix_buffer;
    SsrTemporalMatrixData           temporal_matrix_data{};
    SsrReuseMatrixData              reuse_matrix_data{};
    Matrix4x4f                      previous_view_projection = Matrix4x4f::Identity();
    uint                            history_write_index       = 0;
    bool                            temporal_history_valid    = false;
    bool                            last_temporal_output_valid = false;
    Matrix4x4f                      reuse_previous_view_projection = Matrix4x4f::Identity();
    uint                            reuse_write_index = 0;
    bool                            reuse_history_valid = false;
    bool                            reuse_invalidated = false;
    bool                            reuse_settings_valid = false;
    bool                            reuse_spatial_enabled = false;
    bool                            reuse_temporal_enabled = false;
    int                             reuse_spatial_radius = 0;
    int                             reuse_max_history = 0;
    float                           reuse_depth_threshold = 0.0f;
    float                           reuse_normal_threshold = 0.0f;
    float                           reuse_roughness_threshold = 0.0f;
    bool                            reuse_hiz_enabled = false;
    int                             reuse_hiz_max_mip = 0;
    int                             reuse_ray_march_steps = 0;
    bool                            reuse_jitter_enabled = false;
    bool                            reuse_force_ground = false;
    float                           reuse_ground_normal_threshold = 0.9f;
    float                           reuse_step_base = 0.0f;
    float                           reuse_trace_roughness_threshold = 0.0f;
    float                           reuse_trace_metallic_threshold = 0.0f;
    float                           reuse_ground_roughness_override = -1.0f;
    bool                            reuse_constant_incident_radiance_test = false;
    Matrix4x4f                      debug_accumulation_view = Matrix4x4f::Identity();
    Matrix4x4f                      debug_accumulation_projection = Matrix4x4f::Identity();
    int                             debug_accumulation_sample_count = 0;
    bool                            debug_accumulation_jitter = false;
    bool                            debug_accumulation_hiz_enabled = false;
    int                             debug_accumulation_hiz_max_mip = 0;
    int                             debug_accumulation_seed = 0;
    bool                            debug_accumulation_force_ground = false;
    float                           debug_accumulation_ground_normal_threshold = 0.9f;
    float                           debug_accumulation_roughness_threshold = 0.0f;
    float                           debug_accumulation_metallic_threshold = 0.0f;
    float                           debug_accumulation_step_base = 0.0f;
    float                           debug_accumulation_ground_roughness_override = -1.0f;
    bool                            debug_accumulation_constant_incident_radiance_test = false;
    bool                            debug_accumulation_reference_valid = false;
    bool                            debug_accumulation_invalidated = false;
    bool                            radiance_test_state_valid = false;
    bool                            constant_incident_radiance_test = false;
};

} // namespace Moer::Render::Raster
