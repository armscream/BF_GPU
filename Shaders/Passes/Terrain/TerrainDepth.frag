#version 460
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_buffer_reference2 : require

// Depth-only prepass for the quadtree terrain. Terrain.vert writes the clip-space
// position; this fragment clips the surface to the authored world rectangle and
// writes depth and nothing else.
//
// The result feeds the Hi-Z pyramid built before culling, letting the heightfield
// self-occlude and occlude map geometry in the same frame. The bounds test mirrors
// Terrain.frag so the pyramid never records depth for clipped terrain (which would
// otherwise occlude geometry through the discarded surface).

layout(buffer_reference, std430) readonly buffer TerrainHeightBuffer {
    float data[];
};

struct TerrainNode {
    vec4 gp;
    vec4 grid;
    vec4 morph;
    vec4 page;
    vec4 weld;
};

layout(buffer_reference, std430) readonly buffer TerrainNodeBuffer {
    TerrainNode data[];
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
    vec4 mesh;   // origin.x, origin.z, cell_size, page width
    TerrainDecalBuffer decals;
    uvec2 pad;   // std430 alignment before the trailing vec4
    vec4 decal;  // origin.x, origin.z, resolution, span (metres)
    vec4 bounds; // authored world extent: min x, min z, max x, max z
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

void main() {
    vec4 bounds = pc.terrain.bounds;
    if (v_world.x < bounds.x || v_world.z < bounds.y ||
        v_world.x > bounds.z || v_world.z > bounds.w) discard;
}
