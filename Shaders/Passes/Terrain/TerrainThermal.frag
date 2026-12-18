#version 460
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_buffer_reference2 : require

// Prototype terrain temperature fragment for the dedicated thermal pass. It
// writes normalized temperature (0 = ambient/cold, 1 = hot) into the R16
// thermal G-buffer. An authored terrain material graph overrides this with its
// Temperature channel (see shader_graph.emit_terrain_thermal_fragment).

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

layout(push_constant) uniform PushConstants {
    TerrainRootBuffer terrain;
} pc;

layout(location = 1) in vec3 v_world;
layout(location = 2) in vec3 v_normal;

layout(location = 0) out vec4 out_colour;

void main() {
    vec4 bounds = pc.terrain.bounds;
    if (v_world.x < bounds.x || v_world.z < bounds.y ||
        v_world.x > bounds.z || v_world.z > bounds.w) discard;

    // Soil/rock baseline with gentle slope and spatial variation. Authored
    // graphs replace this with an explicit Temperature channel / mask.
    float slope = clamp(v_normal.y, 0.0, 1.0);
    float variation = 0.5 + 0.5 * sin(v_world.x * 0.37) * cos(v_world.z * 0.41);
    float temp = 0.30 + 0.05 * slope + 0.04 * variation;
    out_colour = vec4(vec3(clamp(temp, 0.0, 1.0)), 1.0);
}
