#version 460
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

// Debug line pass (chunk bounds). The host fills a host-visible array of
// position/colour pairs each frame and passes its device address in the push
// constants, so no vertex input state is needed.

layout(push_constant) uniform PushConstants {
    uint64_t vertexBufferAddr;
    uint64_t pad0;
    mat4 viewProj;
    uint vertexCount;
    uint pad1;
    uint64_t pad2;
} pc;

struct DebugLineVertex {
    // w is padding: vec3 in std430 aligns to 16 bytes, so the host stores
    // both fields as vec4 to keep the array stride identical.
    vec4 position;
    vec4 color;
};

layout(buffer_reference, std430) readonly restrict buffer DebugLineBuffer {
    DebugLineVertex data[];
};

layout(location = 0) out vec3 outColor;

void main() {
    DebugLineVertex v = DebugLineBuffer(pc.vertexBufferAddr).data[gl_VertexIndex];
    gl_Position = pc.viewProj * vec4(v.position.xyz, 1.0);
    outColor = v.color.rgb;
}
