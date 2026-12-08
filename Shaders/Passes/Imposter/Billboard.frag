#version 460
#extension GL_EXT_nonuniform_qualifier : require

// Proxy quad shading. Samples the per-asset billboard/imposter texture through
// the renderer's bindless arrays; a zero/invalid texture falls back to the
// material base colour so a pin is still visible before a proxy texture exists.

layout(set = 1, binding = 3) uniform texture2D bfTextures[];
layout(set = 1, binding = 5) uniform texture2DArray bfTextureArrays[];
layout(set = 1, binding = 6) uniform sampler bfSamplers[];

layout(location = 0) in vec2 inUV;
layout(location = 1) in vec4 inColour;
layout(location = 2) flat in uint inTexture;
layout(location = 0) out vec4 outColor;

vec4 bf_texture(uint packed, vec2 uv) {
    uint ti = packed & 0x00FFFFFFu;
    uint si = packed >> 24u;
    if ((ti & 0x00800000u) != 0u) {
        uint atlas = ti & 0x3FFFu;
        uint layer = (ti >> 14u) & 0xFFu;
        return texture(
            sampler2DArray(bfTextureArrays[nonuniformEXT(atlas)], bfSamplers[nonuniformEXT(si)]),
            vec3(uv, float(layer)));
    }
    return texture(sampler2D(bfTextures[nonuniformEXT(ti)], bfSamplers[nonuniformEXT(si)]), uv);
}

void main() {
    if (inTexture == 0u || inTexture == 0xFFFFFFFFu) {
        outColor = vec4(inColour.rgb, 1.0);
        return;
    }
    vec4 c = bf_texture(inTexture, inUV);
    if (c.a < 0.02) discard;
    outColor = vec4(c.rgb, 1.0);
}
