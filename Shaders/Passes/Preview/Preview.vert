#version 460
#extension GL_EXT_buffer_reference2 : require

// Preview viewport skinning vertex shader. Mirrors the SkinPalette.comp
// contract but reads the CPU-evaluated world-space joint matrices from a
// compact palette buffer (one mat4 per joint). The actor's mesh vertices are
// interleaved Preview_Skin_Vertex records:
//   location 0: vec3 position
//   location 1: vec3 normal
//   location 2: vec4 joint indices (float)
//   location 3: vec4 skin weights

layout(buffer_reference, std430) readonly restrict buffer PreviewPaletteBuffer {
    mat4 data[];
};

// Reached through an 8-byte push pointer to keep the pipeline layout small.
layout(buffer_reference, std430) readonly restrict buffer PreviewPC {
    mat4 viewProj;
    PreviewPaletteBuffer palette;
};

layout(push_constant) uniform PushConstants {
    PreviewPC pc;
};

layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec4 inJoints;
layout(location = 3) in vec4 inWeights;

layout(location = 0) out vec3 outNormal;

void main() {
    mat4 skin = mat4(0.0);
    bool weighted = false;
    for (int i = 0; i < 4; ++i) {
        float w = inWeights[i];
        if (w <= 0.0) continue;
        int joint = int(inJoints[i]);
        if (joint < 0) continue;
        skin += pc.palette.data[joint] * w;
        weighted = true;
    }
    if (!weighted) skin = mat4(1.0);

    vec4 world = skin * vec4(inPosition, 1.0);
    gl_Position = pc.viewProj * world;
    vec3 n = mat3(skin) * inNormal;
    float len = length(n);
    outNormal = len > 1e-6 ? n / len : vec3(0.0, 1.0, 0.0);
}
