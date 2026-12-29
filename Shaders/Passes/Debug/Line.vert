#version 460
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_buffer_reference2 : require

// Debug line pass (chunk bounds). The host fills a host-visible array of
// position/colour pairs each frame and passes its device address in the push
// constants, so no vertex input state is needed.
//
// The address is declared as a buffer reference rather than uint64_t: the
// SPIR-V push constant member is then a 64-bit pointer instead of a 64-bit
// integer, which keeps the shader valid on devices without shaderInt64 (the
// bytes on the wire are identical, so the host struct is unchanged).

struct DebugLineVertex {
    // w is padding: vec3 in std430 aligns to 16 bytes, so the host stores
    // both fields as vec4 to keep the array stride identical.
    vec4 position;
    vec4 color;
};

layout(buffer_reference, std430) readonly restrict buffer DebugLineBuffer {
    DebugLineVertex data[];
};

// Reached through an 8-byte push pointer to keep the pipeline layout small.
layout(buffer_reference, std430) readonly restrict buffer DebugLinePC {
    DebugLineBuffer vertices;
    uvec2 pad0;
    mat4 viewProj;
    uint vertexCount;
    uint pad1;
    uvec2 pad2;
};

layout(push_constant) uniform PushConstants {
    DebugLinePC pc;
};

layout(location = 0) out vec3 outColor;

void main() {
    DebugLineVertex v = pc.vertices.data[gl_VertexIndex];
    gl_Position = pc.viewProj * vec4(v.position.xyz, 1.0);
    outColor = v.color.rgb;
}
