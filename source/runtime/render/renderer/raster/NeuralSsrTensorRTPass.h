/** TensorRT deployment pass for the compact recurrent neural SSR Student. */
#pragma once

#if !defined(WITH_CUDA) || !WITH_CUDA
#error "This header requires WITH_CUDA=1"
#endif

#include "TensorRTPass.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <format>

namespace Moer::Render::Raster {

class SsrNeuralCompositePipeline : public RasterPipeline {
public:
    DEFINE_RASTER_PIPELINE_CLASS(SsrNeuralCompositePipeline);
    DEFINE_SHADER_TEX(input_color_texture);
    DEFINE_SHADER_TEX(neural_prediction_texture);
    DEFINE_SHADER_TEX(lobe_texture);
    DEFINE_SHADER_CONSTANT_STRUCT(SsrNeuralCompositeParam, param);
    DEFINE_SHADER_ARGS(
        input_color_texture,
        neural_prediction_texture,
        lobe_texture,
        param
    );
};

struct NeuralSsrTensorRTResource {
    CudaTexture radiance;
    CudaTexture lobe;
    CudaTexture hit_data;
    CudaTexture glossy_history;
    CudaTexture geometry_history;
    CudaTexture prediction;
    CudaSemaphore semaphore;

    explicit NeuralSsrTensorRTResource(RasterContext& context) :
        radiance(context, context.textures.ssr_radiance.tex),
        lobe(context, context.textures.ssr_lobe.tex),
        hit_data(context, context.textures.ssr_hit_data.tex),
        glossy_history(context, context.textures.ssr_history_glossy.tex),
        geometry_history(context, context.textures.ssr_history_geometry.tex),
        prediction(context, context.textures.ssr_neural_prediction.tex),
        semaphore(context) {}

    NeuralSsrTensorRTResource(const NeuralSsrTensorRTResource&) = delete;
    NeuralSsrTensorRTResource& operator=(const NeuralSsrTensorRTResource&) = delete;
};

class NeuralSsrTensorRTPass {
public:
    explicit NeuralSsrTensorRTPass(RasterContext& context) :
        model_root(
            ConfigManager::GetInstance().GetEditorResourcePath()
            / "ai" / "onnx_models"
        ),
        model_path(
            model_root / "neural_ssr_student.onnx"
        ) {
        GfxPsoCreateInfo pso_info(
            RHIRasterizeInfo::Preset(),
            {},
            {RHIColorAttachmentInfo::Preset(
                context.textures.ssr_neural_composite.tex->GetFormat()
            )}
        );
        composite_pipeline = context.manager.Raster()
                                 .Vertex("core/utils/FullScreenQuad.hlsl")
                                 .Pixel(
                                     "pipelines/postprocess/lighting_effects/"
                                     "SsrNeuralComposite.hlsl"
                                 )
                                 .Build<SsrNeuralCompositePipeline>(
                                     std::move(pso_info)
                                 );
    }

    NeuralSsrTensorRTPass(const NeuralSsrTensorRTPass&) = delete;
    NeuralSsrTensorRTPass& operator=(const NeuralSsrTensorRTPass&) = delete;

    void ReleaseResource(RasterConfig& config) {
        resource.reset();
        history_valid = false;
        config.ssr_neural_history_valid = false;
        if (engine && engine->IsReady()) {
            config.ssr_neural_status = "Resolution changed; waiting for a matching Neural SSR model";
        }
    }

    bool Prepare(
        RasterContext& context,
        RasterConfig&  config,
        bool           runtime_enabled
    ) {
        const int requested_model = config.ssr_neural_model == 1 ? 1 : 0;
        const std::filesystem::path multiscene_teacher_path =
            model_root / "neural_ssr_teacher_multiscene_v2_color_960x540.onnx";
        const std::filesystem::path color_teacher_path =
            model_root / "neural_ssr_teacher_color_960x540.onnx";
        const std::filesystem::path requested_path = model_root / (
            requested_model == 1
                ? (
                    std::filesystem::is_regular_file(multiscene_teacher_path)
                        ? "neural_ssr_teacher_multiscene_v2_color_960x540.onnx"
                        : (
                            std::filesystem::is_regular_file(color_teacher_path)
                                ? "neural_ssr_teacher_color_960x540.onnx"
                                : "neural_ssr_teacher_960x540.onnx"
                        )
                )
                : "neural_ssr_student.onnx"
        );
        if (requested_path != model_path) {
            model_path = requested_path;
            active_model = requested_model;
            resource.reset();
            engine.reset();
            initialization_attempted = false;
            history_valid = false;
        }

        if (config.ssr_neural_reload_requested) {
            config.ssr_neural_reload_requested = false;
            resource.reset();
            engine.reset();
            initialization_attempted = false;
            history_valid = false;
        }

        if (!runtime_enabled) {
            if (was_runtime_enabled) {
                history_valid = false;
            }
            was_runtime_enabled = false;
            config.ssr_neural_history_valid = false;
            config.ssr_neural_model_ready = false;
            if (!config.ssr_neural_enabled) {
                config.ssr_neural_status = std::filesystem::exists(model_path)
                    ? "Neural SSR disabled"
                    : std::format("Model not found: {}", model_path.generic_string());
            } else if (!config.ssr_is_ssr_enabled) {
                config.ssr_neural_status = "Neural SSR is waiting for realtime SSR";
            } else if (config.ssr_sequence_is_capturing) {
                config.ssr_neural_status = "Neural SSR is paused during sequence capture";
            } else if (config.ssr_export_requested) {
                config.ssr_neural_status = "Neural SSR is paused during dataset export";
            } else {
                config.ssr_neural_status = "Neural SSR is paused during SSR diagnostics";
            }
            return false;
        }
        was_runtime_enabled = true;

        if (!EnsureEngine(config)) {
            history_valid = false;
            config.ssr_neural_history_valid = false;
            return false;
        }

        const uint2 resolution = context.GetResolution();
        const float model_aspect = static_cast<float>(model_width) / model_height;
        const float render_aspect = static_cast<float>(resolution.x) / resolution.y;
        if (model_width > static_cast<int>(resolution.x)
            || model_height > static_cast<int>(resolution.y)
            || std::abs(model_aspect - render_aspect) > render_aspect * 0.01f) {
            resource.reset();
            history_valid = false;
            config.ssr_neural_model_ready = false;
            config.ssr_neural_history_valid = false;
            config.ssr_neural_status = std::format(
                "Model {}x{} must fit and match the aspect ratio of render {}x{}",
                model_width,
                model_height,
                resolution.x,
                resolution.y
            );
            return false;
        }

        if (!resource) {
            resource = MakeUnique<NeuralSsrTensorRTResource>(context);
            history_valid = false;
        }
        config.ssr_neural_model_ready = true;
        config.ssr_neural_history_valid = history_valid;
        config.ssr_neural_status = history_valid
            ? "Neural SSR ready; recurrent history is valid"
            : "Neural SSR ready; initializing recurrent history";
        return true;
    }

    bool HasValidHistory() const {
        return history_valid;
    }

    bool CopyLastInferenceBuffers(
        Array<byte>& input,
        Array<byte>& output,
        uint2&       resolution,
        std::string& error
    ) const {
        if (!engine || !engine->IsReady() || model_width <= 0 || model_height <= 0) {
            error = "Neural SSR engine is not ready";
            return false;
        }
        const auto input_it = engine->device_mem_addr_map.find(kInputName);
        const auto output_it = engine->device_mem_addr_map.find(kOutputName);
        const auto input_size_it = engine->device_mem_size_map.find(kInputName);
        const auto output_size_it = engine->device_mem_size_map.find(kOutputName);
        if (
            input_it == engine->device_mem_addr_map.end()
            || output_it == engine->device_mem_addr_map.end()
            || input_size_it == engine->device_mem_size_map.end()
            || output_size_it == engine->device_mem_size_map.end()
        ) {
            error = "Neural SSR TensorRT I/O buffers are unavailable";
            return false;
        }
        input.resize(input_size_it->second);
        output.resize(output_size_it->second);
        cudaError_t result = cudaMemcpy(
            input.data(), input_it->second, input.size(), cudaMemcpyDeviceToHost
        );
        if (result == cudaSuccess) {
            result = cudaMemcpy(
                output.data(), output_it->second, output.size(), cudaMemcpyDeviceToHost
            );
        }
        if (result != cudaSuccess) {
            input.clear();
            output.clear();
            error = std::format(
                "Failed to copy Neural SSR TensorRT buffers: {}",
                cudaGetErrorString(result)
            );
            return false;
        }
        resolution = uint2(
            static_cast<uint>(model_width),
            static_cast<uint>(model_height)
        );
        error.clear();
        return true;
    }

    TextureWithHandle Process(
        RasterContext&    context,
        RasterConfig&     config,
        TextureWithHandle input_image,
        TextureWithHandle fallback_image
    ) {
        if (!resource || !engine || !engine->IsReady()) {
            return fallback_image;
        }

        auto input_it = engine->device_mem_addr_map.find(kInputName);
        auto output_it = engine->device_mem_addr_map.find(kOutputName);
        auto input_size_it = engine->device_mem_size_map.find(kInputName);
        auto output_size_it = engine->device_mem_size_map.find(kOutputName);
        if (
            input_it == engine->device_mem_addr_map.end()
            || output_it == engine->device_mem_addr_map.end()
            || input_size_it == engine->device_mem_size_map.end()
            || output_size_it == engine->device_mem_size_map.end()
            || input_size_it->second
                != static_cast<size_t>(15) * model_width * model_height * sizeof(__half)
            || output_size_it->second
                != static_cast<size_t>(3) * model_width * model_height * sizeof(__half)
        ) {
            config.ssr_neural_model_ready = false;
            config.ssr_neural_status = "TensorRT buffers do not match the Neural SSR contract";
            history_valid = false;
            return fallback_image;
        }

        constexpr uint tile = 16;
        dim3 block_size(tile, tile);
        dim3 model_grid_size(
            (static_cast<uint>(model_width) + tile - 1u) / tile,
            (static_cast<uint>(model_height) + tile - 1u) / tile
        );
        const uint2 render_resolution = context.GetResolution();
        dim3 display_grid_size(
            (render_resolution.x + tile - 1u) / tile,
            (render_resolution.y + tile - 1u) / tile
        );

        resource->semaphore.Signal();
        Moer::Cuda::PackNeuralSsrInput(
            model_grid_size,
            block_size,
            resource->semaphore.stream_to_run,
            resource->radiance.GetSurfaceObjectList(),
            resource->lobe.GetSurfaceObjectList(),
            resource->hit_data.GetSurfaceObjectList(),
            resource->glossy_history.GetSurfaceObjectList(),
            resource->geometry_history.GetSurfaceObjectList(),
            input_it->second,
            static_cast<int>(render_resolution.x),
            static_cast<int>(render_resolution.y),
            model_width,
            model_height,
            history_valid
        );

        cudaError_t cuda_error = cudaGetLastError();
        const bool inference_succeeded = cuda_error == cudaSuccess
            && engine->Run(resource->semaphore.stream_to_run);
        if (inference_succeeded) {
            Moer::Cuda::WriteNeuralSsrPrediction(
                display_grid_size,
                block_size,
                resource->semaphore.stream_to_run,
                resource->prediction.GetSurfaceObjectList(),
                output_it->second,
                model_width,
                model_height,
                static_cast<int>(render_resolution.x),
                static_cast<int>(render_resolution.y)
            );
            cuda_error = cudaGetLastError();
        }
        if (cuda_error == cudaSuccess && inference_succeeded) {
            cuda_error = cudaStreamSynchronize(resource->semaphore.stream_to_run);
        }
        resource->semaphore.Wait();

        if (!inference_succeeded || cuda_error != cudaSuccess) {
            history_valid = false;
            config.ssr_neural_history_valid = false;
            config.ssr_neural_status = cuda_error == cudaSuccess
                ? "Neural SSR inference enqueue failed"
                : std::format(
                    "Neural SSR CUDA failure: {}",
                    cudaGetErrorString(cuda_error)
                );
            return fallback_image;
        }

        history_valid = true;
        config.ssr_neural_history_valid = true;
        config.ssr_neural_status = "Neural SSR running";

        const bool display_override =
            config.ssr_debug_view != ESsrDebugView::NONE
            || (
                config.ssr_is_ground_truth_composite_enabled
                && config.ssr_gt_is_ready
            )
            || (
                config.ssr_is_debug_accumulation_enabled
                && config.ssr_debug_accumulated_frames > 0
            );
        const bool prediction_preview = config.ssr_neural_view > 0;
        if (!prediction_preview && (!config.ssr_is_composite_enabled || display_override)) {
            return fallback_image;
        }

        SsrNeuralCompositeParam param{};
        param.display_intensity = Max(config.ssr_display_intensity, 0.0f);
        param.inverse_reinhard_epsilon = 1e-3f;
        param.preview_mode = static_cast<uint>(std::clamp(config.ssr_neural_view, 0, 2));
        context.cmd_list
            .Gfx(
                composite_pipeline,
                input_image.tex,
                context.textures.ssr_neural_prediction.tex,
                context.textures.ssr_lobe.tex,
                param
            )
            .Draw(
                "Neural SSR Composite",
                context.textures.ssr_neural_composite.GetRect2D(),
                std::move(RasterTool::GetFullScreenDrawDatas()),
                ColorAttachment(context.textures.ssr_neural_composite.tex)
            );
        return context.textures.ssr_neural_composite;
    }

private:
    bool EnsureEngine(RasterConfig& config) {
        if (engine && engine->IsReady()) {
            return true;
        }
        if (initialization_attempted) {
            return false;
        }
        initialization_attempted = true;
        if (!std::filesystem::is_regular_file(model_path)) {
            config.ssr_neural_status = std::format(
                "Model not found: {}",
                model_path.generic_string()
            );
            return false;
        }

        LOG_INFO(
            "Loading Neural SSR {} from '{}'.",
            active_model == 1 ? "Teacher" : "Student",
            model_path.generic_string()
        );
        engine = MakeUnique<TensorRTEngine>(model_path.string());
        if (!engine->IsReady()) {
            config.ssr_neural_status = "TensorRT could not build the Neural SSR model";
            engine.reset();
            return false;
        }

        bool input_found = false;
        bool output_found = false;
        const int tensor_count = engine->engine->getNbIOTensors();
        for (int index = 0; index < tensor_count; ++index) {
            const char* name = engine->engine->getIOTensorName(index);
            input_found |= std::strcmp(name, kInputName) == 0
                && engine->engine->getTensorIOMode(name) == TensorIOMode::kINPUT;
            output_found |= std::strcmp(name, kOutputName) == 0
                && engine->engine->getTensorIOMode(name) == TensorIOMode::kOUTPUT;
        }
        if (!input_found || !output_found) {
            config.ssr_neural_status =
                "ONNX must expose ssr_features input and ssr_prediction output";
            engine.reset();
            return false;
        }

        const Dims input_shape = engine->engine->getTensorShape(kInputName);
        const Dims output_shape = engine->engine->getTensorShape(kOutputName);
        const bool valid_shape =
            input_shape.nbDims == 4
            && output_shape.nbDims == 4
            && input_shape.d[0] == 1
            && input_shape.d[1] == 15
            && output_shape.d[0] == 1
            && output_shape.d[1] == 3
            && input_shape.d[2] == output_shape.d[2]
            && input_shape.d[3] == output_shape.d[3]
            && input_shape.d[2] > 0
            && input_shape.d[3] > 0;
        if (!valid_shape) {
            config.ssr_neural_status = "ONNX I/O shape does not match [1,15,H,W] -> [1,3,H,W]";
            engine.reset();
            return false;
        }
        if (
            engine->engine->getTensorDataType(kInputName) != DataType::kHALF
            || engine->engine->getTensorDataType(kOutputName) != DataType::kHALF
        ) {
            config.ssr_neural_status = "TensorRT Neural SSR I/O must be FP16";
            engine.reset();
            return false;
        }

        model_height = input_shape.d[2];
        model_width = input_shape.d[3];
        config.ssr_neural_model_width = model_width;
        config.ssr_neural_model_height = model_height;
        return true;
    }

    static constexpr const char* kInputName = "ssr_features";
    static constexpr const char* kOutputName = "ssr_prediction";

    std::filesystem::path model_root;
    std::filesystem::path model_path;
    UniquePtr<TensorRTEngine> engine;
    UniquePtr<NeuralSsrTensorRTResource> resource;
    SsrNeuralCompositePipeline composite_pipeline;
    int model_width = 0;
    int model_height = 0;
    int active_model = 0;
    bool initialization_attempted = false;
    bool history_valid = false;
    bool was_runtime_enabled = false;
};

} // namespace Moer::Render::Raster
