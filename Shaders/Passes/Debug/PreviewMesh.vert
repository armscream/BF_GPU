#version 460
#extension GL_EXT_buffer_reference2 : require

// Vertex stage for textured editor preview meshes. Mirrors the preview mesh
// path in Debug_View.odin: the host fills an array of Overlay_Preview_Vertex
// records and passes its device address through a scratch push pointer.

struct PreviewMeshVertex {
    // vec3 aligns to 16 bytes in std430: position occupies bytes 0..11 and the
    // texture index shares the same 16-byte slot at offset 12.
    vec3 position;
    uint textureIndex;
    vec4 color;
    vec2 uv;
    uint alphaTest;
    uint pad;
};

layout(buffer_reference, std430) readonly restrict buffer PreviewMeshVertexBuffer {
    PreviewMeshVertex data[];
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

layout(location = 0) out vec4 outColor;
layout(location = 1) out vec2 outUV;
layout(location = 2) flat out uint outTextureIndex;
layout(location = 3) flat out uint outAlphaTest;

void main() {
    PreviewMeshVertex v = pc.vertices.data[gl_VertexIndex];
    gl_Position = pc.viewProj * vec4(v.position, 1.0);
    outColor = v.color;
    outUV = v.uv;
    outTextureIndex = v.textureIndex;
    outAlphaTest = v.alphaTest;
}
