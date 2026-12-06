#version 460
#extension GL_EXT_buffer_reference2 : require

// Terrain surface pass (Render_Domain.Terrain): a real material shader instead
// of baked vertex colour. It implements the prototype look (base colour +
// world-aligned grid) with a directional term, and reads the same interface the
// Shader Graph emitter produces (v_uv / v_world / v_normal -> out_colour) with
// all differing values in push constants. The bucket selects this pipeline; a
// material only changes the values, so it never creates a shader variant.
//
// The normal comes from screen-space derivatives of the world position, so the
// mesh carries no normal attribute and every LOD/skirt triangle lights right.

struct TerrainVertex {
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

layout(location = 0) in vec2 v_uv;
layout(location = 1) in vec3 v_world;
layout(location = 2) in vec3 v_normal;
layout(location = 0) out vec4 out_colour;

void main() {
    vec3 normal = normalize(v_normal);

    vec3 base = pc.material0.rgb;

    // World-aligned prototype grid, antialiased with fwidth so it stays crisp at
    // any distance and does not shimmer across LOD changes.
    float spacing = max(pc.material0.a, 0.001);
    vec2 coord = v_uv / spacing;
    vec2 grid_dist = abs(fract(coord - 0.5) - 0.5) / max(fwidth(coord), vec2(1e-5));
    float line = 1.0 - min(min(grid_dist.x, grid_dist.y), 1.0);
    vec3 colour = mix(base, base * 0.55, clamp(line * pc.material1.x, 0.0, 1.0));

    // Geometry debug views come from the viewport's view-mode picker. The
    // screen-space / complexity views are resolved by the composite and leave
    // the surface lit. Albedo (3) and Unlit (17) keep the gridded base colour.
    uint dbg = pc.pad2.x;
    if (dbg != 0u) {
        if (dbg == 1u)      colour = vec3(1.0);        // Wireframe
        else if (dbg == 2u) colour = normal * 0.5 + 0.5; // Normals
        else if (dbg == 4u) colour = vec3(0.0);        // Metallic (terrain has none)
        else if (dbg == 5u) colour = vec3(1.0);        // Roughness (terrain is flat)
        out_colour = vec4(colour, 1.0);
        return;
    }

    float ndl = max(dot(normal, normalize(pc.material1.yzw)), 0.0);
    colour *= 0.35 + 0.65 * ndl;

    out_colour = vec4(colour, 1.0);
}
