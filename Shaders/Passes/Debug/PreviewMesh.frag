#version 460
#extension GL_EXT_buffer_reference2 : require

// Fragment stage for textured editor preview meshes. Textures live in one
// device-local buffer of packed RGBA8 texels so the preview path needs no
// descriptor set; the vertex stage passes the sampling index and UV.

layout(buffer_reference, std430) readonly restrict buffer PreviewMeshVertexBuffer {
    uvec4 data[];
};

layout(buffer_reference, std430) readonly restrict buffer PreviewTextureBuffer {
    uint texels[];
};

layout(buffer_reference, std430) readonly restrict buffer PreviewMeshPC {
    PreviewMeshVertexBuffer vertices;
    PreviewTextureBuffer textures;
    mat4 viewProj;
    uint vertexCount;
    uint textureCount;
    uint textureSize;
    uint pad;
};

layout(push_constant) uniform PushConstants {
    PreviewMeshPC pc;
};

layout(location = 0) in vec4 inColor;
layout(location = 1) in vec2 inUV;
layout(location = 2) flat in uint inTextureIndex;
layout(location = 3) flat in uint inAlphaTest;

layout(location = 0) out vec4 outColor;

vec4 unpack_texel(uint texel) {
    return vec4(
        float(texel & 0xFFu),
        float((texel >> 8u) & 0xFFu),
        float((texel >> 16u) & 0xFFu),
        float((texel >> 24u) & 0xFFu)
    ) / 255.0;
}

uint fetch_texel(uint base, uint size, uint x, uint y) {
    uint mask = size - 1u;
    uint wrappedX = x & mask;
    uint wrappedY = y & mask;
    return pc.textures.texels[base + wrappedY * size + wrappedX];
}

vec4 sample_preview_texture(uint textureIndex, vec2 uv) {
    if (textureIndex == 0u || textureIndex > pc.textureCount || pc.textureSize == 0u) {
        return vec4(1.0);
    }
    uint size = pc.textureSize;
    uint slot = textureIndex - 1u;
    uint base = slot * size * size;
    vec2 texel = uv * float(size) - 0.5;
    vec2 floorTexel = floor(texel);
    vec2 f = texel - floorTexel;
    ivec2 p0 = ivec2(floorTexel);
    ivec2 p1 = p0 + ivec2(1);
    uint x0 = uint(p0.x < 0 ? p0.x + int(size) * 4 : p0.x);
    uint y0 = uint(p0.y < 0 ? p0.y + int(size) * 4 : p0.y);
    uint x1 = uint(p1.x < 0 ? p1.x + int(size) * 4 : p1.x);
    uint y1 = uint(p1.y < 0 ? p1.y + int(size) * 4 : p1.y);
    vec4 c00 = unpack_texel(fetch_texel(base, size, x0, y0));
    vec4 c10 = unpack_texel(fetch_texel(base, size, x1, y0));
    vec4 c01 = unpack_texel(fetch_texel(base, size, x0, y1));
    vec4 c11 = unpack_texel(fetch_texel(base, size, x1, y1));
    return mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);
}

void main() {
    vec4 sampled = sample_preview_texture(inTextureIndex, inUV);
    if (inTextureIndex != 0u && inAlphaTest != 0u && sampled.a < 0.5) {
        discard;
    }
    outColor = vec4(inColor.rgb * sampled.rgb, 1.0);
}
