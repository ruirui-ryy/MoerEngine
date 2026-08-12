#pragma once

#include "math/Function.h"
#include "scene/camera/Camera.h"
#include "shader/ShaderPipeline.h"
#include "shaderheaders/shared/raster/post_process/ShaderParameters.h"

#include "RasterConfig.h"
#include "RasterResource.h"
#include "RasterTool.h"

namespace Moer::Render::Raster {

class SsrPipeline : public RasterPipeline {
public:
    DEFINE_RASTER_PIPELINE_CLASS(SsrPipeline);
    DEFINE_SHADER_CONSTANT_STRUCT(SsrPipelineBindlessParam, param);
    DEFINE_SHADER_BINDLESS_ARRAY(bdls);
    DEFINE_SHADER_ARGS(bdls, param);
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
 * TODO: use HiZ buffer to accelerate SSR (now, a simple heuristic and binary search is used for SSR)
 * TODO: glossy ssr
 * TODO: performance optimization
 * TODO: fix some artifacts (jitter)
 */
class SsrPass {
public:
    SsrPass(RasterContext& context) {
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
    }

    TextureWithHandle Process(
        RasterContext&      context,
        const RasterConfig& ui_config,
        const Camera&       camera,
        TextureWithHandle   input_image,
        uint                stochastic_seed
    ) {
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
        param.ssr_is_composite_enabled       = ui_config.ssr_is_composite_enabled ? 1u : 0u;
        param.ssr_debug_view                 = static_cast<uint>(ui_config.ssr_debug_view);
        param.ssr_ground_roughness_override  = ui_config.ssr_dataset_ground_roughness_override;
        param.color_tex                      = input_image.hdl;
        param.normal_tex                     = context.textures.normal.hdl;
        param.depth_tex                      = context.textures.depth_linear_sampler.hdl;
        param.gbuffer_metal_rough_ao         = context.textures.metal_rough_ao.hdl;

        context.cmd_list.Gfx(ssr_pipeline, context.bdls, param)
            .Draw(
                "SSR Pass",
                context.textures.ssr_output.GetRect2D(),
                std::move(RasterTool::GetFullScreenDrawDatas()),
                ColorAttachment(context.textures.ssr_output.tex),
                ColorAttachment(context.textures.ssr_radiance.tex),
                ColorAttachment(context.textures.ssr_hit_data.tex),
                ColorAttachment(context.textures.ssr_lobe.tex)
            );

        ProcessTemporalReprojection(context, ui_config, camera);
        return context.textures.ssr_output;
    }

    void InvalidateHistory() {
        temporal_history_valid = false;
        last_temporal_output_valid = false;
    }

    bool HasValidTemporalOutput() const {
        return last_temporal_output_valid;
    }

private:
    void ProcessTemporalReprojection(
        RasterContext&      context,
        const RasterConfig& ui_config,
        const Camera&       camera
    ) {
        TextureWithHandle history_read =
            history_write_index == 0
            ? context.textures.ssr_history_radiance_1
            : context.textures.ssr_history_radiance_0;
        TextureWithHandle history_write =
            history_write_index == 0
            ? context.textures.ssr_history_radiance_0
            : context.textures.ssr_history_radiance_1;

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
        temporal_param.history_radiance_tex = history_read.hdl;
        temporal_param.depth_tex =
            context.textures.depth_linear_sampler.hdl;
        temporal_param.normal_tex = context.textures.normal.hdl;
        last_temporal_output_valid =
            temporal_history_valid && ui_config.ssr_is_ssr_enabled;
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

    SsrPipeline                     ssr_pipeline;
    SsrTemporalReprojectionPipeline ssr_temporal_pipeline;
    BufferRef                       temporal_matrix_buffer;
    SsrTemporalMatrixData           temporal_matrix_data{};
    Matrix4x4f                      previous_view_projection = Matrix4x4f::Identity();
    uint                            history_write_index       = 0;
    bool                            temporal_history_valid    = false;
    bool                            last_temporal_output_valid = false;
};

} // namespace Moer::Render::Raster
