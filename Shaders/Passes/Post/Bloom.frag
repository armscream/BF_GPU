#version 460
#extension GL_GOOGLE_include_directive : require

// Single-pass bloom: samples the scene-referred HDR target on a 5x5 gaussian
// footprint (the target is a quarter of the screen, so the footprint spans ~20
// texels) and keeps only the part of each sample above the threshold. The
// result is additive in the composite.
//
// The source is a *static* combined sampler (binding 0 of the post set, see
// CREATE_POST_STATIC in Vk_Traditional.odin). Bloom is the heaviest full-screen
// sampling consumer in the frame, so it must not go through the bindless
// runtime descriptor array.

#include "../../Includes/Core.glsl"
#include "../../Includes/Utils/Color.glsl"
#include "../../Includes/PushConstants/PostPassPC.glsl"

layout(push_constant) uniform PushConstants {
    PostPassPC pc;
};

// Binding 0 of the static post set.
layout(set = 0, binding = 0) uniform sampler2D bloomSource;

layout(location = 0) in vec2 outUV;
layout(location = 0) out vec4 outColor;

const float BLOOM_THRESHOLD = 1.0;

void main() {
    // pc.param / pc.param2 carry the source texel size.
    vec2 texel = vec2(pc.param, pc.param2);

    // Threshold in display-referred units so the bright procedural sky only
    // blooms where it actually clips after exposure instead of washing the
    // whole horizon in glow.
    float exposure = pc.exposure;
    if (BF_BUFFER_PRESENT(pc.exposureStateBufferAddr)) {
        float adapted = (pc.exposureStateBufferAddr).exposure;
        if (adapted > 0.0) exposure = adapted;
    }
    exposure = max(exposure, 1e-4);

    vec3 acc = vec3(0.0);
    float wsum = 0.0;
    for (int y = -2; y <= 2; ++y) {
        for (int x = -2; x <= 2; ++x) {
            vec3 c = texture(bloomSource, outUV + vec2(x, y) * texel * 1.5).rgb;
            c = clamp(c, vec3(0.0), vec3(60000.0));
            float l = max(max(c.r, c.g), c.b) * exposure;
            c *= max(l - BLOOM_THRESHOLD, 0.0) / max(l, 1e-4);
            float w = exp(-float(x * x + y * y) * 0.25);
            acc += c * w;
            wsum += w;
        }
    }

    outColor = vec4(acc / wsum, 1.0);
}
