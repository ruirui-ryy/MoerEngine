#include "shared/raster/ShaderParameters.h"

[[vk::binding(0, 0)]] Texture2D<float4> current_radiance_texture;
[[vk::binding(1, 0)]] RWTexture2D<float4> rw_accumulation_texture;
[[vk::push_constant]] ConstantBuffer<Moer::SsrDebugAccumulationParam> param;

[numthreads(8, 8, 1)]
void main(uint3 dispatch_thread_id : SV_DispatchThreadID) {
    uint width;
    uint height;
    rw_accumulation_texture.GetDimensions(width, height);
    uint2 pixel = dispatch_thread_id.xy;
    if (pixel.x >= width || pixel.y >= height) {
        return;
    }

    float4 current = current_radiance_texture.Load(int3(pixel, 0));
    if (any(isnan(current)) || any(isinf(current))) {
        current = 0.0;
    }

    if (param.accumulated_frames == 0) {
        rw_accumulation_texture[pixel] = current;
        return;
    }

    float4 previous = rw_accumulation_texture[pixel];
    if (any(isnan(previous)) || any(isinf(previous))) {
        previous = 0.0;
    }

    float current_weight = rcp(float(param.accumulated_frames + 1u));
    rw_accumulation_texture[pixel] = lerp(previous, current, current_weight);
}
