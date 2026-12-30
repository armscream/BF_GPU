#version 460
#extension GL_EXT_buffer_reference2 : require

layout(early_fragment_tests) in;

// Debug terrain overdraw accumulation. The host re-draws the terrain overlay
// mesh into the additive R16_UNORM target with Terrain.vert; this fragment adds
// one fixed step per shaded fragment, matching Passes/Debug/Overdraw.frag. The
// depth-aware pipeline tests against the prepared terrain depth and writes no
// depth, so hidden terrain fragments reject before this shader runs. It applies
// the same authored-bounds clip as the surface pass, so clipped terrain does
// not show up in the overdraw view.

layout(buffer_reference, std430) readonly buffer TerrainHeightBuffer {
    float data[];
};

layout(buffer_reference, std430) readonly buffer TerrainNodeBuffer {
    vec4 data[];
};

layout(buffer_reference, std430) readonly buffer TerrainDecalBuffer {
    uint data[];
};

layout(buffer_reference, std430) readonly buffer TerrainSplatBuffer {
    uint data[];
};

layout(buffer_reference, std430) readonly restrict buffer TerrainRootBuffer {
    TerrainHeightBuffer heights;
    TerrainNodeBuffer nodes;
    vec4 mesh;
    TerrainDecalBuffer decals;
    uvec2 pad;
    vec4 decal;
    vec4 bounds;
    vec4 lod;
    vec2 lod2;
    TerrainSplatBuffer splat;
    vec4 splat_info;
    vec4 splat_params;
};

// Only the root reference is needed; the block covers the pushed range's prefix.
layout(push_constant) uniform PushConstants {
    TerrainRootBuffer terrain;
} pc;

layout(location = 1) in vec3 v_world;
layout(location = 0) out vec4 out_colour;

// 1/32: the R16_UNORM target saturates after 32 overlapping fragments.
const float OVERDRAW_STEP = 1.0 / 32.0;

void main() {
    vec4 bounds = pc.terrain.bounds;
    if (v_world.x < bounds.x || v_world.z < bounds.y ||
        v_world.x > bounds.z || v_world.z > bounds.w) discard;
    out_colour = vec4(OVERDRAW_STEP);
}
