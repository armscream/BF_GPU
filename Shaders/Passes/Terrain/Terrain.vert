#version 460
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_buffer_reference2 : require

// Terrain surface pass (Render_Domain.Terrain). The editor pushes a world-space
// triangle list through the overlay mesh channel; this stage transforms it and
// forwards the interface the Shader Graph emitter targets:
//   location 0: vec2 v_uv     (world XZ, world-aligned)
//   location 1: vec3 v_world
//   location 2: vec3 v_normal (fragment derives the real normal)
// An emitted surface fragment can replace Terrain.frag without touching this.
//
// PC_Terrain mirrors the host struct in BF_GPU/Debug_View.odin (128 bytes).

struct TerrainVertex {
    // w is padding: vec3 in std430 aligns to 16 bytes, so the host stores both
    // fields as vec4 to keep the array stride identical.
    vec4 position;
    vec4 colour;
};

layout(buffer_reference, std430) readonly restrict buffer TerrainVertexBuffer {
    TerrainVertex data[];
};

layout(push_constant) uniform PushConstants {
    TerrainVertexBuffer vertices;
    uvec2 pad0;
    mat4 viewProj;
    uint vertexCount;
    uint pad1;
    uvec2 pad2;
    vec4 material0; // xyz base colour, w grid spacing (m)
    vec4 material1; // x grid strength, yzw sun dir
} pc;

layout(location = 0) out vec2 v_uv;
layout(location = 1) out vec3 v_world;
layout(location = 2) out vec3 v_normal;

void main() {
    TerrainVertex v = pc.vertices.data[gl_VertexIndex];
    v_world = v.position.xyz;
    v_uv = v_world.xz;
    // The host packs the heightfield normal into the vertex colour slot, so the
    // mesh needs no extra attribute. Fall back to up for degenerate samples.
    vec3 n = v.colour.xyz;
    v_normal = dot(n, n) > 1e-8 ? normalize(n) : vec3(0.0, 1.0, 0.0);
    gl_Position = pc.viewProj * vec4(v_world, 1.0);
}
