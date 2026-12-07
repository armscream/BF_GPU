#version 460

// MSAA resolve. Averages the multisampled geometry colour and writes the
// nearest depth sample into the single-sample HDR/depth targets the post chain
// reads. One fullscreen pass; the sample count arrives as a push constant.

layout(push_constant) uniform PushConstants {
    uint sampleCount;
} pc;

// Multisampled geometry targets, bound as texture2DMS views.
layout(set = 0, binding = 0) uniform sampler2DMS resolveColor;
layout(set = 0, binding = 1) uniform sampler2DMS resolveDepth;

layout(location = 0) out vec4 outColor;

void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    int n = max(int(pc.sampleCount), 1);

    vec4 color = vec4(0.0);
    float depth = 1.0;
    for (int i = 0; i < n; i++) {
        color += texelFetch(resolveColor, p, i);
        depth = min(depth, texelFetch(resolveDepth, p, i).r);
    }

    outColor = color / float(n);
    gl_FragDepth = depth;
}
