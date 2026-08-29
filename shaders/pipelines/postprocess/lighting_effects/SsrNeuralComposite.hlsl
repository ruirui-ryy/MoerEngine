#include "shared/raster/ShaderParameters.h"

[[vk::binding(0, 0)]] Texture2D<float4> input_color_texture;
[[vk::binding(1, 0)]] Texture2D<float4> neural_prediction_texture;
[[vk::binding(2, 0)]] Texture2D<float4> lobe_texture;
[[vk::push_constant]] ConstantBuffer<Moer::SsrNeuralCompositeParam> param;

float3 inverse_reinhard(float3 ldr) {
    ldr = clamp(ldr, 0.0, 1.0);
    return ldr / max(1.0 - ldr, param.inverse_reinhard_epsilon.xxx);
}

float4 main(float4 screen_position : SV_Position) : SV_Target0 {
    int2 pixel = int2(screen_position.xy);
    float3 input_color = input_color_texture.Load(int3(pixel, 0)).rgb;
    float4 lobe = lobe_texture.Load(int3(pixel, 0));
    float3 prediction_ldr = clamp(
        neural_prediction_texture.Load(int3(pixel, 0)).rgb,
        0.0,
        1.0
    );

    // The lobe is generated for every SSR-eligible primary pixel, including
    // ray misses that the network is expected to inpaint. Do not use the raw
    // SSR hit mask here, or off-screen/missing reflections would be discarded.
    bool reflective_pixel = dot(abs(lobe), float4(1.0, 1.0, 1.0, 1.0)) > 1e-6;
    // Preview modes intentionally return the network's Reinhard-LDR tensor
    // directly. RasterRenderer presents this texture after tonemapping so it
    // matches the clamp(prediction, 0, 1) evaluation PNG contract.
    if (param.preview_mode != 0) {
        if (param.preview_mode == 2 && !reflective_pixel) {
            prediction_ldr = 0.0;
        }
        return float4(prediction_ldr, 1.0);
    }
    float3 reflection = reflective_pixel
        ? inverse_reinhard(prediction_ldr)
        : 0.0;
    if (any(isnan(reflection)) || any(isinf(reflection))) {
        reflection = 0.0;
    }
    // Both the input and target are half-float render targets. Keep a corrupt
    // near-one network output from overflowing the final composite to Inf.
    float3 composite = max(input_color, 0.0)
        + reflection * max(param.display_intensity, 0.0);
    return float4(min(composite, 65000.0), 1.0);
}
