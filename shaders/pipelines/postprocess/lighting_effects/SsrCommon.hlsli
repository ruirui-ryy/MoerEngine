#ifndef MOER_SSR_COMMON_HLSLI
#define MOER_SSR_COMMON_HLSLI

namespace Ssr {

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

} // namespace Ssr

#endif
