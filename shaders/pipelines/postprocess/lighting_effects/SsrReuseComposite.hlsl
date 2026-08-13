#include "shared/raster/ShaderParameters.h"

[[vk::binding(0, 0)]] Texture2D<float4> input_color_texture;
[[vk::binding(1, 0)]] Texture2D<float4> reused_radiance_texture;
[[vk::push_constant]] ConstantBuffer<Moer::SsrReuseCompositeParam> param;

float4 main(float4 screen_position : SV_Position) : SV_Target0 {
    int2 pixel = int2(screen_position.xy);
    float3 input_color = input_color_texture.Load(int3(pixel, 0)).rgb;
    float3 reflection = reused_radiance_texture.Load(int3(pixel, 0)).rgb;
    if (any(isnan(reflection)) || any(isinf(reflection))) {
        reflection = 0.0;
    }
    return float4(input_color + reflection * max(param.display_intensity, 0.0), 1.0);
}
