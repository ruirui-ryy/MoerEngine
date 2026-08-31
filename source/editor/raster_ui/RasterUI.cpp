#include "RasterUI.h"

#include "config/ConfigManager.h"

#include <imgui.h>
#include <imgui_internal.h>
#include <string_view>

namespace Moer {

RasterUI::RasterUI(RasterConfig& config) : m_cooperative_ops_ui(config), m_config(config) {
    if (ConfigManager::GetInstance().GetConfig().engine.render.raster.low_quality_mode) {
        m_config.ao_mode = EAoMode::SSAO;

        m_config.shadow_map_mode                     = EShadowMapMode::CSM;
        m_config.shadow_csm_num_of_cascades          = 1;
        m_config.shadow_csm_sm_size                  = 2048;
        m_config.shadow_csm_cover_ratio_of_camera[0] = 0.03f;

        m_config.aa_mode = EAaMode::FXAA_SIMPLIFIED;
    }

    if (ConfigManager::GetInstance().GetConfig().engine.render.raster.enable_shadow == false) {
        m_config.shadow_map_mode = EShadowMapMode::NONE;
    }
}

void RasterUI::ShowConfig() {
    if (!ImGui::TreeNode("Raster Settings")) {
        return;
    }

    auto draw_border = [&]() {
        // 获取选项的矩形区域
        ImVec2 min = ImGui::GetItemRectMin();
        ImVec2 max = ImGui::GetItemRectMax();
        // 绘制边框
        ImGui::GetWindowDrawList()->AddRect(min, max, IM_COL32(255, 255, 255, 255));
    };

    if (ImGui::TreeNode(
            "Output Frame Buffer",
            "Output: [%s]",
            m_frame_buffer_and_name_array[m_config.selected_frame_buffer_index].GetTexture()->GetName().data()
        )) {
        for (uint i = 0; i < m_frame_buffer_and_name_array.size(); i++) {
            if (ImGui::Selectable(
                    m_frame_buffer_and_name_array[i].GetTexture()->GetName().data(),
                    m_config.selected_frame_buffer_index == i
                )) {
                m_config.selected_frame_buffer_index = i;
            }
            draw_border();
        }
        ImGui::TreePop();
    }

    // MARK: Geometry & Culling
    if (ImGui::TreeNode("Geometry & Culling")) {

        auto toggle_button = [](const char* label, bool& value) {
            ImGui::PushStyleColor(
                ImGuiCol_Button, value ? IM_COL32(70, 130, 95, 255) : IM_COL32(65, 65, 65, 255)
            );
            ImGui::PushStyleColor(
                ImGuiCol_ButtonHovered, value ? IM_COL32(85, 155, 115, 255) : IM_COL32(85, 85, 85, 255)
            );
            ImGui::PushStyleColor(
                ImGuiCol_ButtonActive, value ? IM_COL32(55, 105, 80, 255) : IM_COL32(45, 45, 45, 255)
            );
            if (ImGui::Button(label, ImVec2(120.0f, 0.0f))) {
                value = !value;
            }
            ImGui::PopStyleColor(3);
        };

        toggle_button("Frustum Cull", m_config.enable_frustum_culling);

        toggle_button("Occlusion Cull", m_config.enable_occlusion_culling);

        ImGui::SliderFloat("LOD Threshold (px)", &m_config.cluster_lod_error_threshold, 0.1f, 16.0f);

        ImGui::SliderInt(
            "Force LOD Level", &m_config.force_lod_level, -1, 8, m_config.force_lod_level < 0 ? "Auto" : "%d"
        );

        static const char* debug_vis_names[] = {"Off", "Cluster ID", "frac(UV)", "Vertex Normal"};
        ImGui::Combo("Debug Visualization", &m_config.geometry_debug_visualization, debug_vis_names, 4);

        // Culling Statistics
        {
            ImGui::Separator();
            ImGui::Text("Culling Statistics:");
            ImGui::Indent();

            if (m_config.culling_stats.total_instances_before == 0 &&
                m_config.culling_stats.lod_culled_instances == 0) {
                ImGui::TextDisabled("  Waiting for data...");
            } else {
                const auto& stats = m_config.culling_stats;

                // LOD 信息（独立展示，不混入剔除条形图）
                const uint lod_active = stats.total_instances_before;
                const uint lod_total  = lod_active + stats.lod_culled_instances;
                ImGui::TextColored(
                    ImVec4(0.51f, 0.39f, 0.82f, 1.0f), "LOD active: %u / %u primitives", lod_active, lod_total
                );

                // 几何剔除统计（基于 LOD active 的 instance）
                ImGui::Text(
                    "Culling: %u / %u visible\n(frustum %u, occlusion %u)",
                    stats.total_instances_after,
                    stats.total_instances_before,
                    stats.frustum_culled_instances,
                    stats.occlusion_culled_instances
                );

                ImVec2 bar_size(ImGui::GetContentRegionAvail().x, 18.0f);
                bar_size.x = bar_size.x < 150.0f ? 150.0f : bar_size.x;

                ImVec2      bar_min = ImGui::GetCursorScreenPos();
                ImVec2      bar_max(bar_min.x + bar_size.x, bar_min.y + bar_size.y);
                ImDrawList* draw_list = ImGui::GetWindowDrawList();

                ImGui::InvisibleButton("##CullingRatioBar", bar_size);

                const float total = float(stats.total_instances_before);
                const float frustum_width =
                    total > 0 ? bar_size.x * float(stats.frustum_culled_instances) / total : 0;
                const float occlusion_width =
                    total > 0 ? bar_size.x * float(stats.occlusion_culled_instances) / total : 0;
                float rendered_width = bar_size.x - frustum_width - occlusion_width;
                if (rendered_width < 0.0f) {
                    rendered_width = 0.0f;
                }

                const ImU32 frustum_color   = IM_COL32(220, 95, 80, 255);
                const ImU32 occlusion_color = IM_COL32(225, 170, 75, 255);
                const ImU32 rendered_color  = IM_COL32(80, 155, 120, 255);

                float cursor_x = bar_min.x;
                draw_list->AddRectFilled(
                    ImVec2(cursor_x, bar_min.y),
                    ImVec2(cursor_x + frustum_width, bar_max.y),
                    frustum_color,
                    0.0f
                );
                cursor_x += frustum_width;
                draw_list->AddRectFilled(
                    ImVec2(cursor_x, bar_min.y),
                    ImVec2(cursor_x + occlusion_width, bar_max.y),
                    occlusion_color,
                    0.0f
                );
                cursor_x += occlusion_width;
                draw_list->AddRectFilled(
                    ImVec2(cursor_x, bar_min.y),
                    ImVec2(cursor_x + rendered_width, bar_max.y),
                    rendered_color,
                    0.0f
                );
                draw_list->AddRect(bar_min, bar_max, IM_COL32(255, 255, 255, 90), 3.0f);

                ImGui::PushStyleColor(ImGuiCol_Text, frustum_color);
                ImGui::TextUnformatted("Frustum");
                ImGui::PopStyleColor();
                ImGui::SameLine();
                ImGui::PushStyleColor(ImGuiCol_Text, occlusion_color);
                ImGui::TextUnformatted("Occlusion");
                ImGui::PopStyleColor();
                ImGui::SameLine();
                ImGui::PushStyleColor(ImGuiCol_Text, rendered_color);
                ImGui::TextUnformatted("Rendered");
                ImGui::PopStyleColor();
            }
            ImGui::Unindent();
            ImGui::Separator();
        }

        ImGui::Checkbox("Enable Alpha Test", &m_config.geometry_enable_alpha_test);
        ImGui::SliderFloat("Alpha Cutoff", &m_config.geometry_alpha_test_blend_pixel_cutoff, 0.0f, 1.0f);

        ImGui::TreePop();
    }

    // MARK: Shading
    if (ImGui::TreeNode(
            "Shading", "Shading: [%s]", s_shading_mode_name_map.at(m_config.shading_mode).c_str()
        )) {

        // 有多个ShadingMode的时候，再显示这个选项
        // for (uint i = 0; i < s_shading_mode_name_map.size(); i++) {
        //     auto cur_enum = static_cast<EShadingMode>(i);
        //     if (ImGui::Selectable(
        //             s_shading_mode_name_map.at(cur_enum).c_str(), m_config.shading_mode == cur_enum
        //         )) {
        //         m_config.shading_mode = cur_enum;
        //     }
        //     draw_border();
        // }
        // ImGui::Separator();

        if (m_config.shading_mode == EShadingMode::DEFAULT_PBR) {
            // TODO: 添加注释，不然没人知道这些设置有什么用
            ImGui::Text("BRDF Settings:");

            // BRDF, Multi-Scatter
            ImGui::Checkbox("MultiScatter (Kulla-Conty)", &m_config.shading_brdf_enable_multi_scatter);

            // Spacing
            ImGui::Dummy(ImVec2(0.0f, 5.0f));

            // NDF
            ImGui::Text("NDF:");
            for (uint i = 0; i < s_brdf_ndf_mode_name_map.size(); i++) {
                auto cur_enum = static_cast<EBrdfNdfMode>(i);
                if (ImGui::Selectable(
                        s_brdf_ndf_mode_name_map.at(cur_enum).c_str(),
                        m_config.shading_brdf_NDF_mode == cur_enum
                    )) {
                    m_config.shading_brdf_NDF_mode = cur_enum;
                }
                draw_border();
            }

            // Spacing
            ImGui::Dummy(ImVec2(0.0f, 5.0f));

            // Geometry Function
            ImGui::Text("Geometry Function:");
            for (uint i = 0; i < s_brdf_geometry_mode_name_map.size(); i++) {
                auto cur_enum = static_cast<EBrdfGMode>(i);
                if (ImGui::Selectable(
                        s_brdf_geometry_mode_name_map.at(cur_enum).c_str(),
                        m_config.shading_brdf_G_mode == cur_enum
                    )) {
                    m_config.shading_brdf_G_mode = cur_enum;
                }
                draw_border();
            }
            if (m_config.shading_brdf_G_mode == EBrdfGMode::G_SCHLICK) {
                // Light Source is IBL
                ImGui::Checkbox("Light Source is IBL", &m_config.shading_brdf_G_is_ibl);
            }
            ImGui::Dummy(ImVec2(0.0f, 5.0f));

            ImGui::TextDisabled(
                "Directional and point lights use the GT-aligned GGX diffuse + specular path. "
                "Legacy BRDF controls remain for unsupported light types only."
            );

        }

        ImGui::Separator();
        ImGui::Dummy(ImVec2(0.0f, 5.0f));

        ImGui::Checkbox("Enable Extra Ambient", &m_config.shading_enable_extra_ambient);
        ImGui::SliderFloat("Ambient Intensity", &m_config.shading_extra_ambient_intensity, 0.0f, 1.0f);
        ImGui::SliderFloat3("Ambient Color", (float*)&m_config.shading_extra_ambient_color, 0.0f, 1.0f);

        ImGui::TreePop();
    }

    // MARK: Tonemapping
    // Tonemapping究极重要，所以放到最开头，以提示用户调节选项
    if (ImGui::TreeNode("Tonemapping")) {

        ImGui::Checkbox("Enable Auto Exposure", &m_config.tonemapping_ae.enabled);

        // 自动曝光或手动曝光都可以调整Exposure EV
        ImGui::SliderFloat("Exposure EV", &m_config.tonemapping_exposure_ev, -15.0f, 10.0f);

        // 自动曝光
        if (m_config.tonemapping_ae.enabled) {

            ImGui::Checkbox("Visualize (Try this!)", &m_config.tonemapping_ae.debug_visualize);

            ImGui::Checkbox("Enable ACES ToneMapping", &m_config.tonemapping_ae.aces_tonemapping_enabled);

            ImGui::SliderFloat("Luminance(log2) Min", &m_config.tonemapping_ae.log2lum_min, -20.0f, 5.0f);
            ImGui::SliderFloat("Luminance(log2) Max", &m_config.tonemapping_ae.log2lum_max, -5.0f, 20.0f);
            m_config.tonemapping_ae.log2lum_min =
                Min(m_config.tonemapping_ae.log2lum_min, m_config.tonemapping_ae.log2lum_max);
            m_config.tonemapping_ae.log2lum_max =
                Max(m_config.tonemapping_ae.log2lum_min, m_config.tonemapping_ae.log2lum_max);

            ImGui::SliderFloat(
                "Histogram Low Percentile", &m_config.tonemapping_ae.histogram_low_percentile, 0.0f, 1.0f
            );
            ImGui::SliderFloat(
                "Histogram High Percentile", &m_config.tonemapping_ae.histogram_high_percentile, 0.0f, 1.0f
            );
            m_config.tonemapping_ae.histogram_low_percentile =
                Min(m_config.tonemapping_ae.histogram_low_percentile,
                    m_config.tonemapping_ae.histogram_high_percentile);
            m_config.tonemapping_ae.histogram_high_percentile =
                Max(m_config.tonemapping_ae.histogram_low_percentile,
                    m_config.tonemapping_ae.histogram_high_percentile);

            ImGui::SliderFloat(
                "Eye Adaptation Speed (Up)", &m_config.tonemapping_ae.eye_adaptation_speed_up, 0.1f, 10.0f
            );
            ImGui::SliderFloat(
                "Eye Adaptation Speed (Down)", &m_config.tonemapping_ae.eye_adaptation_speed_down, 0.1f, 10.0f
            );

        } else {

            // 手动曝光
            ImGui::Checkbox("Enable Reinhard Tone Mapping", &m_config.tonemapping_reinhard_enabled);
        }

        ImGui::TreePop();
    }

    // MARK: Bloom
    if (ImGui::TreeNode("Bloom", "Bloom: [%s]", (m_config.bloom_enabled ? "Enable" : "Disable"))) {
        if (ImGui::Selectable("Enable", m_config.bloom_enabled)) {
            m_config.bloom_enabled = true;
        }
        draw_border();
        if (ImGui::Selectable("Disable", !m_config.bloom_enabled)) {
            m_config.bloom_enabled = false;
        }
        draw_border();

        ImGui::TreePop();
    }

    // MARK: Shadow
    if (ImGui::TreeNode(
            "Shadow", "Shadow: [%s]", s_shadow_map_mode_name_map.at(m_config.shadow_map_mode).c_str()
        )) {

        ImGui::Text("Only project 1st Dir.Light");

        for (uint i = 0; i < s_shadow_map_mode_name_map.size(); i++) {
            EShadowMapMode cur_enum = static_cast<EShadowMapMode>(i);
            if (ImGui::Selectable(
                    s_shadow_map_mode_name_map.at(cur_enum).c_str(), m_config.shadow_map_mode == cur_enum
                )) {
                m_config.shadow_map_mode = cur_enum;
            }
            draw_border();
        }

        ImGui::Checkbox("Enable PCSS", &m_config.shadow_pcss_enabled);
        if (m_config.shadow_pcss_enabled) {
            ImGui::SliderFloat("Light Size World", &m_config.shadow_pcss_light_size_world, 0.001f, 0.1f);
        }

        auto csm_common_param = [&]() {
            ImGui::SliderInt("Num of Cascades", &m_config.shadow_csm_num_of_cascades, 1, CSM_MAX_CASCADES);
            ImGui::SliderInt("Shadow Map Size", &m_config.shadow_csm_sm_size, 512, 4096);
            ImGui::Checkbox("Visualize CSM Cascade", &m_config.shadow_csm_visualize_cascade);
            if (m_config.shadow_csm_visualize_cascade) {
                ImGui::TextDisabled("Cascade Colors:");

                static const ImVec4 s_cascade_visualize_colors[CSM_MAX_CASCADES] = {
                    ImVec4(0.96f, 0.24f, 0.24f, 1.0f),
                    ImVec4(0.96f, 0.58f, 0.18f, 1.0f),
                    ImVec4(0.25f, 0.78f, 0.32f, 1.0f),
                    ImVec4(0.20f, 0.45f, 0.96f, 1.0f)
                };
                static const char* s_cascade_visualize_color_names[CSM_MAX_CASCADES] = {
                    "Cascade 0: Red", "Cascade 1: Orange", "Cascade 2: Green", "Cascade 3: Blue"
                };

                for (int i = 0; i < m_config.shadow_csm_num_of_cascades; i++) {
                    ImGui::TextColored(
                        s_cascade_visualize_colors[i], "%s", s_cascade_visualize_color_names[i]
                    );
                }
            }
            ImGui::Checkbox("Enable CSM Blend", &m_config.shadow_csm_blend_option);
            if (m_config.shadow_csm_blend_option) {
                ImGui::SliderFloat("Blend Percentage", &m_config.shadow_csm_blend_percentage, 0, 1);
            }
        };

        auto csm_shadow_cache_param = [&]() {
            ImGui::Separator();
            ImGui::Checkbox("Enable Shadow Cache", &m_config.shadow_cache_enabled);
            ImGui::TextWrapped(
                "First N cascades always refresh. Later cascades may reuse cached shadow maps when camera "
                "motion stays below threshold."
            );
            ImGui::SliderInt(
                "Disable Cache For First N Cascades",
                &m_config.shadow_cache_disable_first_n_cascades,
                0,
                m_config.shadow_csm_num_of_cascades
            );
            m_config.shadow_cache_disable_first_n_cascades =
                Max(0,
                    Min(m_config.shadow_cache_disable_first_n_cascades, m_config.shadow_csm_num_of_cascades));
            for (int i = 0; i < m_config.shadow_csm_num_of_cascades; i++) {
                ImGui::SliderFloat(
                    std::format("Cascade {} Cache Move Threshold (Texels)", i).c_str(),
                    &m_config.shadow_cache_camera_move_threshold_in_texels[i],
                    0.0f,
                    128.0f
                );
            }
        };

        if (m_config.shadow_map_mode == EShadowMapMode::POINT_CUBE) { // Point Cube
            ImGui::SliderInt("Shadow Map Size", &m_config.shadow_csm_sm_size, 512, 4096);
        } else if (m_config.shadow_map_mode == EShadowMapMode::CSM) { // CSM
            csm_common_param();
            float mx = 0.0f;
            for (int i = 0; i < m_config.shadow_csm_num_of_cascades; i++) {
                ImGui::SliderFloat(
                    std::format("{}-th CSM Cover Ratio", i).c_str(),
                    &m_config.shadow_csm_cover_ratio_of_camera[i],
                    0.0f,
                    (i < m_config.shadow_csm_num_of_cascades - 1) ? 0.2f : 1.0f
                );
                m_config.shadow_csm_cover_ratio_of_camera[i] =
                    Max(m_config.shadow_csm_cover_ratio_of_camera[i], mx);
                mx = m_config.shadow_csm_cover_ratio_of_camera[i];
            }
            csm_shadow_cache_param();
        } else if (m_config.shadow_map_mode == EShadowMapMode::CSM_AUTO) { // CSM_Auto
            csm_common_param();
            ImGui::SliderFloat("Lerp Factor", &m_config.shadow_csm_lerp_factor, 0, 1);
            csm_shadow_cache_param();
        }

        ImGui::TreePop();
    }

    // MARK: AO
    if (ImGui::TreeNode(
            "Ambient Occlusion", "Ambient Occlusion: [%s]", s_ao_mode_name_map.at(m_config.ao_mode).c_str()
        )) {

        assert(s_ao_mode_name_map.size() == static_cast<uint32>(EAoMode::NUM));
        for (uint i = 0; i < s_ao_mode_name_map.size(); i++) {
            EAoMode cur_enum = static_cast<EAoMode>(i);
            if (ImGui::Selectable(s_ao_mode_name_map.at(cur_enum).c_str(), m_config.ao_mode == cur_enum)) {
                m_config.ao_mode = cur_enum;
            }
            draw_border();
        }

        ImGui::Separator();
        ImGui::Checkbox("Half Resolution AO", &m_config.ao_half_resolution);

        if (m_config.ao_mode == EAoMode::SSAO || m_config.ao_mode == EAoMode::SSAO_AO_ONLY) {
            ImGui::SliderFloat("Intensity", &m_config.ssao_intensity, 0.0f, 2.0f);
            ImGui::SliderFloat("Ray Trace Radius", &m_config.ssao_max_distance, 0.0f, 5.0f);
            ImGui::SliderInt("Samples Per Pixel", &m_config.ssao_spp, 1, 32);
            ImGui::SliderInt("Sample Radius", &m_config.ssao_sample_radius, 1, 32);

        } else if (m_config.ao_mode == EAoMode::RTAO || m_config.ao_mode == EAoMode::RTAO_AO_ONLY) {
            ImGui::SliderFloat("Intensity", &m_config.rtao_intensity, 0.0f, 1.0f);
            ImGui::SliderFloat("Ray Trace Radius", &m_config.rtao_ray_trace_distance, 0.0f, 20.0f);
            ImGui::SliderInt("Samples Per Pixel", &m_config.rtao_spp, 1, 32);

            ImGui::Text("RTAO Sample Mode:");
            assert(s_rtao_sample_mode_name_map.size() == static_cast<uint32>(ERtaoSampleMode::NUM));
            for (uint i = 0; i < s_rtao_sample_mode_name_map.size(); i++) {
                ERtaoSampleMode cur_enum = static_cast<ERtaoSampleMode>(i);
                if (ImGui::Selectable(
                        s_rtao_sample_mode_name_map.at(cur_enum).c_str(),
                        m_config.rtao_sample_mode == cur_enum
                    )) {
                    m_config.rtao_sample_mode = cur_enum;
                }
                draw_border();
            }

            ImGui::Separator();

            ImGui::Checkbox("Enable RTAO TAA Denoiser", &m_config.rtao_denoiser_enable);

            // Denoiser 启用后才能启用 Reprojection
            if (m_config.rtao_denoiser_enable) {
                ImGui::SliderFloat(
                    "Denoiser History Ratio", &m_config.rtao_denoiser_history_ratio, 0.0f, 1.0f
                );

                ImGui::Checkbox("Enable RTAO Reprojection", &m_config.rtao_denoiser_reprojection_enable);
            } else {
                // m_config.rtao_denoiser_reprojection_enable = false;
            }

            // 启用 Reprojection 后才能启用 Validation
            if (m_config.rtao_denoiser_reprojection_enable) {
                ImGui::Checkbox("Enable RTAO Validation", &m_config.rtao_denoiser_validation_enable);
                ImGui::Checkbox("Enable RTAO History Clamp", &m_config.rtao_denoiser_history_clamp_enable);
                ImGui::Checkbox(
                    "Enable RTAO Motion Weighting", &m_config.rtao_denoiser_motion_weighting_enable
                );
            } else {
                // m_config.rtao_denoiser_validation_enable = false;
            }

            // 启用 Validation 后的额外选项
            if (m_config.rtao_denoiser_validation_enable) {
                ImGui::SliderFloat(
                    "Validation Depth Threshold", &m_config.rtao_denoiser_valid_depth_threshold, 0.0f, 0.1f
                );
                ImGui::SliderFloat(
                    "Validation Normal Threshold", &m_config.rtao_denoiser_valid_normal_threshold, 0.0f, 1.0f
                );
            }

        } else if (m_config.ao_mode == EAoMode::SSDO || m_config.ao_mode == EAoMode::SSDO_AO_ONLY) {
            ImGui::SliderFloat("Intensity", &m_config.ssao_intensity, 0.0f, 2.0f);
            ImGui::SliderFloat("Indirect Intensity", &m_config.ssdo_indirect_intensity, 0.0f, 2.0f);
            ImGui::SliderFloat("Ray Trace Radius", &m_config.ssdo_max_distance, 0.0f, 20.0f);
            ImGui::SliderInt("Samples Per Pixel", &m_config.ssao_spp, 1, 16);
            ImGui::SliderFloat("Sample Radius", &m_config.ssdo_sample_radius, 0.0f, 5.0f);
            ImGui::SliderFloat("Depth Bias", &m_config.ssdo_depth_bias, 0.0f, 0.1f);
        }

        ImGui::TreePop();
    }

    // MARK: SSR
    if (ImGui::TreeNode(
            "SSR", "SSR Trace: [%s]", (m_config.ssr_is_ssr_enabled == 1 ? "Enable" : "Disable")
        )) {
        if (ImGui::Selectable("Enable Trace", m_config.ssr_is_ssr_enabled == 1)) {
            m_config.ssr_is_ssr_enabled = 1;
        }
        draw_border();
        if (ImGui::Selectable("Disable Trace", m_config.ssr_is_ssr_enabled == 0)) {
            m_config.ssr_is_ssr_enabled = 0;
        }
        draw_border();

        ImGui::Checkbox("Composite Reflection", &m_config.ssr_is_composite_enabled);
        ImGui::SliderFloat(
            "Reflection Display Intensity",
            &m_config.ssr_display_intensity,
            0.0f,
            64.0f,
            "%.2fx"
        );
        ImGui::TextDisabled(
            "1.0x = physical comparison; higher values are display/art direction only. "
            "Does not affect tensors, history, GT, or exports."
        );
        ImGui::SeparatorText("Neural SSR");
#if WITH_CUDA
        ImGui::BeginDisabled(m_config.ssr_sequence_is_capturing);
        ImGui::Checkbox("Enable Neural SSR (TensorRT)", &m_config.ssr_neural_enabled);
        ImGui::EndDisabled();
        const char* neural_models[] = {
            "Student (multi-scene v2, 960x540)",
            "Teacher (multi-scene v2, 960x540)",
        };
        if (ImGui::Combo(
                "Neural Model",
                &m_config.ssr_neural_model,
                neural_models,
                IM_ARRAYSIZE(neural_models)
            )) {
            m_config.ssr_neural_reload_requested = true;
        }
        ImGui::SameLine();
        if (ImGui::Button("Reload Neural Model")) {
            m_config.ssr_neural_reload_requested = true;
        }
        ImGui::TextWrapped("%s", m_config.ssr_neural_status.c_str());
        if (m_config.ssr_neural_model_width > 0 && m_config.ssr_neural_model_height > 0) {
            ImGui::TextDisabled(
                "Model: %d x %d, history: %s",
                m_config.ssr_neural_model_width,
                m_config.ssr_neural_model_height,
                m_config.ssr_neural_history_valid ? "valid" : "initializing"
            );
        }
        ImGui::TextDisabled(
            "Model path: asset/ai/onnx_models/%s. "
            "The fixed ONNX shape may be lower than render resolution but must match its aspect ratio."
            ,
            m_config.ssr_neural_model == 1
                ? "neural_ssr_teacher_multiscene_v2_color_960x540.onnx (Sponza fallback enabled)"
                : "neural_ssr_student.onnx (multi-scene v2 color, 960x540)"
        );
        ImGui::TextDisabled(
            "Neural SSR replaces the realtime reflection composite only. "
            "GT/debug views and dataset exports keep their original contracts."
        );
        const char* neural_views[] = {
            "Composite",
            "Prediction Raw (evaluation LDR)",
            "Prediction Masked (evaluation LDR)",
        };
        ImGui::Combo(
            "Neural View",
            &m_config.ssr_neural_view,
            neural_views,
            IM_ARRAYSIZE(neural_views)
        );
        ImGui::TextDisabled(
            "Prediction views bypass reflection intensity, scene composite, bloom, and tonemapping."
        );
        ImGui::BeginDisabled(!m_config.ssr_neural_model_ready);
        if (ImGui::Button("Export Neural Snapshot")) {
            m_config.ssr_neural_snapshot_requested = true;
        }
        ImGui::EndDisabled();
        ImGui::TextDisabled(
            "Snapshot includes TensorRT NCHW input/output, 1spp SSR, Teacher LDR/HDR, composite, and available GT."
        );
        ImGui::TextWrapped("%s", m_config.ssr_neural_snapshot_status.c_str());
#else
        ImGui::BeginDisabled(true);
        ImGui::Checkbox("Enable Neural SSR (TensorRT)", &m_config.ssr_neural_enabled);
        ImGui::EndDisabled();
        ImGui::TextDisabled("Requires configuring and rebuilding MoerEngine with WITH_CUDA=ON.");
#endif
        ImGui::Checkbox(
            "Composite Accumulated 1spp Reference",
            &m_config.ssr_is_debug_accumulation_enabled
        );
        ImGui::BeginDisabled(!m_config.ssr_is_debug_accumulation_enabled);
        ImGui::SliderInt(
            "Accumulation Target Frames",
            &m_config.ssr_debug_accumulation_target_frames,
            16,
            4096
        );
        if (ImGui::Button("Reset 1spp Accumulation")) {
            m_config.ssr_debug_accumulation_reset_requested = true;
        }
        ImGui::SameLine();
        ImGui::Text("%u frames", m_config.ssr_debug_accumulated_frames);
        ImGui::EndDisabled();
        if (
            m_config.ssr_is_debug_accumulation_enabled
            && !m_config.ssr_is_stochastic_glossy_enabled
        ) {
            ImGui::TextDisabled("Enable Stochastic Glossy (1 spp) to accumulate its expected value.");
        } else if (
            m_config.ssr_is_debug_accumulation_enabled
            && m_config.aa_mode == EAaMode::SMAA_T2X
        ) {
            ImGui::TextDisabled("Use a non-temporal AA mode so the fixed-camera reference can converge.");
        } else if (m_config.ssr_is_debug_accumulation_enabled) {
            ImGui::TextDisabled("Keep the camera and scene still; changes reset the running average.");
        }

        static const char* ssr_debug_view_names[] = {
            "None",
            "Radiance",
            "Hit Mask",
            "Hit UV",
            "Hit Distance",
            "Edge Factor",
            "Lobe Radii (x16)",
            "Lobe Direction",
        };
        int ssr_debug_view = static_cast<int>(m_config.ssr_debug_view);
        if (ImGui::Combo(
                "Debug View", &ssr_debug_view, ssr_debug_view_names, IM_ARRAYSIZE(ssr_debug_view_names)
            )) {
            m_config.ssr_debug_view = static_cast<ESsrDebugView>(ssr_debug_view);
        }

        if (m_config.ssr_is_ssr_enabled == 1) {
            ImGui::Checkbox("Enable Jitter", &m_config.ssr_is_enable_jitter);
            ImGui::Checkbox("Stochastic Glossy (1 spp)", &m_config.ssr_is_stochastic_glossy_enabled);
            ImGui::Checkbox("Hi-Z Ray Traversal", &m_config.ssr_is_hiz_enabled);
            ImGui::BeginDisabled(!m_config.ssr_is_hiz_enabled);
            ImGui::SliderInt("Hi-Z Maximum Mip", &m_config.ssr_hiz_max_mip, 0, 10);
            ImGui::EndDisabled();
            ImGui::Checkbox("Spatial Ray Reuse", &m_config.ssr_is_spatial_reuse_enabled);
            ImGui::Checkbox("Temporal Ray Reuse", &m_config.ssr_is_temporal_reuse_enabled);
            ImGui::BeginDisabled(
                !m_config.ssr_is_spatial_reuse_enabled
                && !m_config.ssr_is_temporal_reuse_enabled
            );
            ImGui::SliderInt("Reuse Spatial Radius", &m_config.ssr_reuse_spatial_radius, 0, 2);
            ImGui::SliderInt("Reuse Maximum History", &m_config.ssr_reuse_max_history, 1, 64);
            ImGui::SliderFloat(
                "Reuse Depth Threshold",
                &m_config.ssr_reuse_depth_threshold,
                0.0001f,
                0.02f,
                "%.4f"
            );
            ImGui::SliderFloat(
                "Reuse Normal Threshold",
                &m_config.ssr_reuse_normal_threshold,
                0.5f,
                1.0f,
                "%.3f"
            );
            ImGui::SliderFloat(
                "Reuse Roughness Threshold",
                &m_config.ssr_reuse_roughness_threshold,
                0.01f,
                0.5f,
                "%.3f"
            );
            if (ImGui::Button("Reset Ray Reuse History")) {
                m_config.ssr_reuse_reset_requested = true;
            }
            ImGui::SameLine();
            ImGui::Text("%u frames", m_config.ssr_reuse_history_frames);
            ImGui::EndDisabled();
            ImGui::TextDisabled("Reuse affects display only; raw 1spp tensors and exports stay unchanged.");
            ImGui::InputInt("Stochastic Seed", &m_config.ssr_stochastic_seed);
            ImGui::Checkbox("Force Ground Enable SSR", &m_config.ssr_is_force_ground_enable_ssr);
            ImGui::BeginDisabled(!m_config.ssr_is_force_ground_enable_ssr);
            ImGui::SliderFloat(
                "Ground Normal Y Threshold",
                &m_config.ssr_ground_normal_threshold,
                0.5f,
                1.0f,
                "%.3f"
            );
            ImGui::SliderFloat(
                "Ground Roughness Override",
                &m_config.ssr_dataset_ground_roughness_override,
                -1.0f,
                1.0f,
                "%.3f"
            );
            ImGui::TextDisabled("Threshold uses the normal-mapped shading normal; try 0.5-0.7 for Sponza floor.");
            ImGui::TextDisabled("Roughness -1 uses the material; <=0.01 is treated as a delta-mirror test.");
            ImGui::EndDisabled();
            ImGui::TextDisabled("Rays Per Pixel: 1");
            ImGui::SliderInt("Ray March Steps", &m_config.ssr_sample_count, 1, 64);
            ImGui::SliderFloat("Step Base", &m_config.ssr_step_base, 0.0f, 0.1f);
            ImGui::SliderFloat("Roughness Threshold", &m_config.ssr_roughness_threshold, 0.0f, 1.0f);
            ImGui::SliderFloat("Metallic Threshold", &m_config.ssr_metallic_threshold, 0.0f, 1.0f);

            ImGui::SeparatorText("Radiance Contract Tests");
            ImGui::BeginDisabled(
                m_config.ssr_sequence_is_recording || m_config.ssr_sequence_is_capturing
            );
            if (ImGui::Checkbox(
                    "Constant White Incident Radiance Test",
                    &m_config.ssr_constant_incident_radiance_test
                )) {
                if (m_config.ssr_constant_incident_radiance_test) {
                    m_config.ssr_radiance_decomposition_test = false;
                }
                m_config.ssr_debug_accumulation_reset_requested = true;
                m_config.ssr_reuse_reset_requested              = true;
                m_config.ssr_gt_accumulated_spp                 = 0;
                m_config.ssr_gt_is_generating                   = false;
                m_config.ssr_gt_is_ready                        = false;
            }
            ImGui::EndDisabled();
            ImGui::TextDisabled(
                "Diagnostic export only: replaces SSR hit radiance and GT traced radiance with 1. "
                "Also forces the same ideal-mirror direction; GT 1 spp is sufficient."
            );
            ImGui::BeginDisabled(
                m_config.ssr_sequence_is_recording || m_config.ssr_sequence_is_capturing
            );
            if (ImGui::Checkbox(
                    "Radiance Decomposition Test",
                    &m_config.ssr_radiance_decomposition_test
                )) {
                if (m_config.ssr_radiance_decomposition_test) {
                    m_config.ssr_constant_incident_radiance_test = false;
                }
                m_config.ssr_gt_accumulated_spp = 0;
                m_config.ssr_gt_is_generating   = false;
                m_config.ssr_gt_is_ready        = false;
            }
            ImGui::EndDisabled();
            ImGui::TextDisabled(
                "Diagnostic export only: records SSR incident radiance/weight, Raster lighting "
                "before AO with and without directional shadows, same-hit RT direct visibility, "
                "same-direction primary RT agreement, and the GT environment split."
            );

            ImGui::Separator();
            ImGui::Text("Ground Truth Reference");
            ImGui::BeginDisabled(m_config.ssr_sequence_is_capturing);
            if (ImGui::InputInt("GT Target SPP", &m_config.ssr_gt_target_spp)) {
                m_config.ssr_gt_accumulated_spp = 0;
                m_config.ssr_gt_is_generating   = false;
                m_config.ssr_gt_is_ready        = false;
            }
            ImGui::InputInt("GT Samples / Frame", &m_config.ssr_gt_samples_per_frame);
            ImGui::SliderInt("GT Max Path Bounces", &m_config.ssr_gt_max_path_bounces, 1, 8);
            ImGui::SliderFloat("GT Preview Exposure", &m_config.ssr_gt_preview_exposure, 1.0f, 128.0f);
            m_config.ssr_gt_target_spp        = Max(1, Min(m_config.ssr_gt_target_spp, 16384));
            m_config.ssr_gt_samples_per_frame = Max(1, Min(m_config.ssr_gt_samples_per_frame, 64));
            m_config.ssr_gt_max_path_bounces  = Max(1, Min(m_config.ssr_gt_max_path_bounces, 8));

            const bool  gt_aa_supported = m_config.aa_mode != EAaMode::SMAA_T2X;
            const char* gt_button_label = (m_config.ssr_gt_is_generating || m_config.ssr_gt_is_ready) ?
                                              "Restart GT Accumulation" :
                                              "Generate GT Reference";
            ImGui::BeginDisabled(!gt_aa_supported);
            if (ImGui::Button(gt_button_label)) {
                m_config.ssr_gt_generation_requested = true;
                m_config.ssr_export_requested        = false;
            }
            ImGui::EndDisabled();
            if (!gt_aa_supported) {
                ImGui::TextDisabled("GT accumulation requires a non-temporal AA mode.");
            }
            if (m_config.ssr_gt_is_generating) {
                ImGui::SameLine();
                if (ImGui::Button("Cancel GT")) {
                    m_config.ssr_gt_cancel_requested = true;
                }
            }

            const float       gt_progress = static_cast<float>(m_config.ssr_gt_accumulated_spp) /
                                            static_cast<float>(Max(m_config.ssr_gt_target_spp, 1));
            const std::string gt_progress_text =
                std::format("{} / {} spp", m_config.ssr_gt_accumulated_spp, m_config.ssr_gt_target_spp);
            ImGui::ProgressBar(Min(gt_progress, 1.0f), ImVec2(-1.0f, 0.0f), gt_progress_text.c_str());
            ImGui::BeginDisabled(!m_config.ssr_gt_is_ready);
            ImGui::Checkbox(
                "Composite Ground Truth Reference",
                &m_config.ssr_is_ground_truth_composite_enabled
            );
            ImGui::EndDisabled();
            if (m_config.ssr_is_ground_truth_composite_enabled && !m_config.ssr_gt_is_ready) {
                ImGui::TextDisabled("GT composite will activate after accumulation completes.");
            } else if (m_config.ssr_is_ground_truth_composite_enabled) {
                ImGui::TextDisabled("GT replaces realtime SSR only in the final display composite.");
            }
            if (
                m_config.ssr_is_ground_truth_composite_enabled
                && m_config.ssr_is_debug_accumulation_enabled
            ) {
                ImGui::TextDisabled("GT has display priority over the accumulated 1spp reference.");
            }
            ImGui::TextDisabled(
                "Keep camera and scene still while accumulating. "
                "This is a multi-bounce path-traced reference; no OptiX denoiser."
            );

            ImGui::BeginDisabled(!m_config.ssr_gt_is_ready);
            if (ImGui::Button("Export Current SSR Training Frame + GT")) {
                m_config.ssr_export_requested = true;
            }
            ImGui::EndDisabled();
            if (m_config.ssr_export_requested) {
                ImGui::TextDisabled("Waiting for a valid SSR history frame and GT...");
            }
            ImGui::EndDisabled();

            ImGui::Separator();
            ImGui::Text("Automatic Sequence Capture");
            ImGui::BeginDisabled(m_config.ssr_sequence_is_recording || m_config.ssr_sequence_is_capturing);
            ImGui::InputInt("Sequence Frames", &m_config.ssr_sequence_target_frames);
            ImGui::InputInt("Recording Stride", &m_config.ssr_sequence_record_stride);
            ImGui::EndDisabled();
            m_config.ssr_sequence_target_frames = Max(1, Min(m_config.ssr_sequence_target_frames, 1000));
            m_config.ssr_sequence_record_stride = Max(1, Min(m_config.ssr_sequence_record_stride, 600));

            ImGui::SeparatorText("Dataset Randomization");
            ImGui::BeginDisabled(m_config.ssr_sequence_is_recording || m_config.ssr_sequence_is_capturing);
            ImGui::Checkbox("Enable Sequence Randomization", &m_config.ssr_dataset_randomization_enabled);
            if (m_config.ssr_dataset_randomization_enabled) {
                ImGui::InputInt("Random Seed", &m_config.ssr_dataset_random_seed);
                ImGui::InputInt("Variations Per Recorded Path", &m_config.ssr_dataset_variation_count);
                ImGui::Checkbox("Randomize Base Color", &m_config.ssr_dataset_randomize_base_color);
                ImGui::Checkbox("Randomize Roughness", &m_config.ssr_dataset_randomize_roughness);
                if (m_config.ssr_dataset_randomize_roughness) {
                    ImGui::TextUnformatted("Roughness Min");
                    ImGui::SetNextItemWidth(-1.0f);
                    ImGui::SliderFloat(
                        "##SSR Dataset Roughness Min",
                        &m_config.ssr_dataset_roughness_min,
                        0.0f,
                        m_config.ssr_dataset_roughness_max,
                        "%.3f"
                    );
                    ImGui::TextUnformatted("Roughness Max");
                    ImGui::SetNextItemWidth(-1.0f);
                    ImGui::SliderFloat(
                        "##SSR Dataset Roughness Max",
                        &m_config.ssr_dataset_roughness_max,
                        m_config.ssr_dataset_roughness_min,
                        1.0f,
                        "%.3f"
                    );
                    if (!m_config.ssr_is_force_ground_enable_ssr) {
                        ImGui::TextDisabled(
                            "Enable Force Ground SSR for ground roughness randomization."
                        );
                    }
                }
                ImGui::Checkbox("Randomize Camera Path", &m_config.ssr_dataset_randomize_camera);
                if (m_config.ssr_dataset_randomize_camera) {
                    ImGui::TextUnformatted("Camera Position Offset (% Scene Diagonal)");
                    ImGui::SetNextItemWidth(-1.0f);
                    ImGui::SliderFloat(
                        "##SSR Dataset Camera Position",
                        &m_config.ssr_dataset_camera_position_ratio,
                        0.0f,
                        0.1f,
                        "%.3f"
                    );
                    ImGui::TextUnformatted("Camera Yaw Offset");
                    ImGui::SetNextItemWidth(-1.0f);
                    ImGui::SliderFloat(
                        "##SSR Dataset Camera Yaw",
                        &m_config.ssr_dataset_camera_yaw_degrees,
                        0.0f,
                        45.0f,
                        "%.1f deg"
                    );
                    ImGui::TextUnformatted("Camera Pitch Offset");
                    ImGui::SetNextItemWidth(-1.0f);
                    ImGui::SliderFloat(
                        "##SSR Dataset Camera Pitch",
                        &m_config.ssr_dataset_camera_pitch_degrees,
                        0.0f,
                        30.0f,
                        "%.1f deg"
                    );
                    ImGui::TextUnformatted("Camera FOV Offset");
                    ImGui::SetNextItemWidth(-1.0f);
                    ImGui::SliderFloat(
                        "##SSR Dataset Camera FOV",
                        &m_config.ssr_dataset_camera_fov_degrees,
                        0.0f,
                        20.0f,
                        "%.1f deg"
                    );
                }
                ImGui::TextDisabled(
                    "One material/camera variation is held fixed for the complete temporal sequence."
                );
                ImGui::TextDisabled("Base color affects opaque, non-emissive materials.");
                ImGui::TextDisabled("Roughness affects only upward-facing Force Ground pixels.");
            }
            ImGui::EndDisabled();
            m_config.ssr_dataset_variation_count = Max(1, Min(m_config.ssr_dataset_variation_count, 64));
            m_config.ssr_dataset_roughness_min   = Max(0.0f, Min(m_config.ssr_dataset_roughness_min, 1.0f));
            m_config.ssr_dataset_roughness_max =
                Max(m_config.ssr_dataset_roughness_min, Min(m_config.ssr_dataset_roughness_max, 1.0f));
            m_config.ssr_dataset_camera_position_ratio =
                Max(0.0f, Min(m_config.ssr_dataset_camera_position_ratio, 0.1f));

            if (!m_config.ssr_sequence_is_recording) {
                ImGui::BeginDisabled(m_config.ssr_sequence_is_capturing);
                if (ImGui::Button("Record Camera Sequence")) {
                    m_config.ssr_sequence_record_requested = true;
                }
                ImGui::EndDisabled();
            } else {
                if (ImGui::Button("Stop Recording")) {
                    m_config.ssr_sequence_stop_record_requested = true;
                }
            }
            ImGui::SameLine();
            ImGui::Text(
                "%d / %d poses", m_config.ssr_sequence_recorded_frames, m_config.ssr_sequence_target_frames
            );

            const bool sequence_capture_supported =
                gt_aa_supported && m_config.ssr_is_ssr_enabled && m_config.ssr_sequence_recorded_frames > 0 &&
                !m_config.ssr_sequence_is_recording && !m_config.ssr_sequence_is_capturing;
            ImGui::BeginDisabled(!sequence_capture_supported);
            if (ImGui::Button("Capture Recorded Sequence + GT")) {
                m_config.ssr_sequence_capture_requested = true;
            }
            ImGui::EndDisabled();

            if (m_config.ssr_sequence_is_recording || m_config.ssr_sequence_is_capturing) {
                ImGui::SameLine();
                if (ImGui::Button("Cancel Sequence")) {
                    m_config.ssr_sequence_cancel_requested = true;
                }
            }

            if (m_config.ssr_sequence_is_capturing) {
                const float sequence_progress =
                    static_cast<float>(m_config.ssr_sequence_capture_frame) /
                    static_cast<float>(Max(m_config.ssr_sequence_recorded_frames, 1));
                const std::string sequence_progress_text = std::format(
                    "variation {} / {}, frame {} / {}, GT {} / {} spp",
                    m_config.ssr_sequence_capture_variation,
                    m_config.ssr_dataset_randomization_enabled ? m_config.ssr_dataset_variation_count : 1,
                    m_config.ssr_sequence_capture_frame,
                    m_config.ssr_sequence_recorded_frames,
                    m_config.ssr_gt_accumulated_spp,
                    m_config.ssr_gt_target_spp
                );
                ImGui::ProgressBar(
                    Min(sequence_progress, 1.0f), ImVec2(-1.0f, 0.0f), sequence_progress_text.c_str()
                );
                ImGui::TextDisabled("Camera input is locked while recorded poses are replayed.");
            }
            ImGui::TextDisabled(
                "Recording starts on the first camera movement; replay generates one GT per pose."
            );
            ImGui::TextDisabled("Output: <workspace>/saved/ssr_dataset");
        } else {
            ImGui::TextDisabled(
                "Enable SSR tracing to configure sampling, generate GT, or capture datasets."
            );
        }

        ImGui::TreePop();
    }

    // MARK: Cooperative Ops
    m_cooperative_ops_ui.ShowConfig();

    // MARK: Skybox
    if (ImGui::TreeNode("Skybox")) {

        ImGui::Checkbox("Enable Exposure Correction", &m_config.skybox_exposure_correct_enabled);
        ImGui::SliderFloat(
            "Exp.Cect. Factor (log10)", &m_config.skybox_exposure_correct_factor_log10, -3.0f, 1.0f
        );

        ImGui::TreePop();
    }

    // MARK: Denoiser
    if (ImGui::TreeNode(
            "Denoiser",
            "Denoiser: [%s]",
            s_denoiser_mode_name_map.at(static_cast<EDenoiserMode>(m_config.denoiser_mode)).c_str()
        )) {

        assert(s_denoiser_mode_name_map.size() == static_cast<uint32>(EDenoiserMode::NUM));
        for (uint i = 0; i < s_denoiser_mode_name_map.size(); i++) {
            EDenoiserMode cur_enum = static_cast<EDenoiserMode>(i);
            if (ImGui::Selectable(
                    s_denoiser_mode_name_map.at(cur_enum).c_str(), m_config.denoiser_mode == cur_enum
                )) {
                m_config.denoiser_mode = cur_enum;
            }
            draw_border();
        }

        ImGui::Separator();

        ImGui::SliderInt("双边滤波 Radius", &m_config.denoiser_bfd_kernel_radius, 1, 10);
        ImGui::SliderFloat(
            "双边滤波 SpatialSigma^2", &m_config.denoiser_bfd_spatial_sigma_square, 1.0f, 150.0f
        );
        ImGui::SliderFloat("双边滤波 RangeSigma^2", &m_config.denoiser_bfd_range_sigma_square, 0.001f, 0.05f);

        ImGui::TreePop();
    }

#if WITH_CUDA
    // MARK: AI - Upsample
    if (ImGui::TreeNode(
            "Upsample",
            "Upsample: [%s]",
            s_upsample_mode_name_array[static_cast<uint32>(m_config.upsample_mode)].c_str()
        )) {

        ImGui::Text("目前需要在RasterTextures.h中编译期启用");

        for (uint i = 0; i < s_upsample_mode_name_array.size(); i++) {
            if (ImGui::Selectable(
                    s_upsample_mode_name_array[i].c_str(),
                    m_config.upsample_mode == static_cast<EUpsampleMode>(i)
                )) {
                m_config.upsample_mode = static_cast<EUpsampleMode>(i);
            }
            draw_border();
        }

        if (m_config.upsample_mode == EUpsampleMode::BILINEAR) {
            ImGui::SliderInt("Input Size", &m_config.inSize_x, 0, 1500);
            ImGui::SliderInt("Output Size X", &m_config.outSize_x, 0, 3000);
            ImGui::SliderInt("Output Size Y", &m_config.outSize_y, 0, 3000);
        }

        ImGui::TreePop();
    }

    // MARK: AI - CUDA
    if (ImGui::TreeNode("CUDA", "CUDA: [%s]", (m_config.ai_is_cuda_enabled == 1 ? "Enable" : "Disable"))) {
        if (ImGui::Selectable("Enable", m_config.ai_is_cuda_enabled == 1)) {
            m_config.ai_is_cuda_enabled = 1;
            // 自动选择out_final_output
            for (uint i = 0; i < s_ai_trt_visualize_buffer_array.size(); i++) {
                if (strcmp(s_ai_trt_visualize_buffer_array[i].c_str(), "Engine2 out_final_output") == 0) {
                    m_config.ai_trt_visualize_buffer_idx = i;
                }
            }
            // 自动启用RTAO
            if (m_config.ao_mode != EAoMode::RTAO) {
                m_config.ao_mode = EAoMode::RTAO;
                LOG_INFO("Ambient Occlusion Mode switched to RTAO automatically.");
            }
        }
        draw_border();
        if (ImGui::Selectable("Disable", m_config.ai_is_cuda_enabled == 0)) {
            m_config.ai_is_cuda_enabled = 0;
        }
        draw_border();

        // 这里这个选项，是为了修复ONNX网络无法处理HDR的问题
        // 此处使用了一个非常简单的Reinhard ToneMapping，没有自动曝光。所以明亮处会过曝
        ImGui::Checkbox("Force LDR Input & Output", &m_config.ai_trt_force_ldr);

        if (m_config.ai_is_cuda_enabled == 1) {
            for (uint i = 0; i < s_ai_trt_visualize_buffer_array.size(); i++) {
                if (ImGui::Selectable(
                        s_ai_trt_visualize_buffer_array[i].c_str(), m_config.ai_trt_visualize_buffer_idx == i
                    )) {
                    m_config.ai_trt_visualize_buffer_idx = i;
                    m_config.ai_trt_visualize_buffer     = s_ai_trt_visualize_buffer_array[i];
                }
                draw_border();
            }
        }

        ImGui::TreePop();
    }
#endif

    // MARK: Anti-Aliasing
    if (ImGui::TreeNode(
            "Anti-Aliasing", "Anti-Aliasing: [%s]", s_aa_mode_name_map.at(m_config.aa_mode).c_str()
        )) {

        assert(s_aa_mode_name_map.size() == static_cast<uint32>(EAaMode::NUM));
        for (uint i = 0; i < s_aa_mode_name_map.size(); i++) {
            EAaMode cur_enum = static_cast<EAaMode>(i);
            if (ImGui::Selectable(s_aa_mode_name_map.at(cur_enum).c_str(), m_config.aa_mode == cur_enum)) {
                m_config.aa_mode = cur_enum;
            }
            draw_border();
        }
        ImGui::TreePop();
    }

    if (ImGui::TreeNode("Debug")) {
        ImGui::SliderFloat("Debug Param", &m_config.debug_param, 0.0f, 1.0f);

        ImGui::Separator(); // 分割线

        ImGui::Checkbox("Enable FPS Limit", &m_config.debug_fps_limit_enable);
        if (m_config.debug_fps_limit_enable) {
            ImGui::SliderFloat("FPS Limit", &m_config.debug_fps_limit, 0.5f, 240.0f);
        }
        ImGui::TreePop();
    }

    ImGui::TreePop();
}

Render::TextureView RasterUI::GetSelectedFrameBuffer() const {
    return m_frame_buffer_and_name_array[m_config.selected_frame_buffer_index];
}

void RasterUI::RegisterFrameBuffers(const Array<Render::TextureView>& frame_buffer_and_name_array) {
    m_frame_buffer_and_name_array = frame_buffer_and_name_array;

    static bool b_first_load = true;
    if (b_first_load) {
        b_first_load = false;

        m_config.selected_frame_buffer_index = GetDefaultSelectedFrameBufferIndex();
    }

    assert(
        m_config.selected_frame_buffer_index < m_frame_buffer_and_name_array.size() &&
        "Invalid default selected frame buffer index"
    );
}

uint RasterUI::GetDefaultSelectedFrameBufferIndex() const {
    const std::string default_selected_frame_buffer_name = "tonemapping_output";

    for (uint i = 0; i < m_frame_buffer_and_name_array.size(); ++i) {
        if (m_frame_buffer_and_name_array[i].GetTexture()->GetName() == default_selected_frame_buffer_name) {
            return i;
        }
    }

    assert(false && "Invalid default selected frame buffer index");
    return uint(0);
}

} // namespace Moer
