#version 460
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_nonuniform_qualifier : require

layout(set = 1, binding = 3) uniform texture2D bfTextures[];
layout(set = 1, binding = 5) uniform texture2DArray bfTextureArrays[];
layout(set = 1, binding = 6) uniform sampler bfSamplers[];

// Static per-pass scene resources: same bindings the traditional forward pass uses.
layout(set = 2, binding = 2) uniform samplerCube bfEnvironment;
layout(set = 2, binding = 3) uniform samplerCube bfIrradiance;
layout(set = 2, binding = 4) uniform sampler2D bfBrdfLut;

// Terrain surface pass (Render_Domain.Terrain): a real material shader instead
// of baked vertex colour. It implements the prototype look (base colour +
// world-aligned grid) with a directional term, and reads the same interface the
// Shader Graph emitter produces (v_uv / v_world / v_normal -> out_colour) with
// all differing values in push constants. The bucket selects this pipeline; a
// material only changes the values, so it never creates a shader variant.
//
// The normal comes from screen-space derivatives of the world position, so the
// mesh carries no normal attribute and every LOD triangle lights right.
//
// Micro decals (footprints, tyre tracks) are a normal-depth layer, not geometry:
// this shader samples the world-space RGBA8 layer and perturbs only the shading
// normal, so collision and the height field are untouched.

struct TerrainVertex {
    vec4 position;
    vec4 colour;
};

layout(buffer_reference, std430) readonly restrict buffer TerrainVertexBuffer {
    TerrainVertex data[];
};

struct TerrainNode {
    vec4 gp;
    vec4 grid;
    vec4 morph;
    vec4 page;
    vec4 weld;
};

layout(buffer_reference, std430) readonly buffer TerrainHeightBuffer {
    float data[];
};

layout(buffer_reference, std430) readonly buffer TerrainNodeBuffer {
    TerrainNode data[];
};

layout(buffer_reference, std430) readonly buffer TerrainDecalBuffer {
    uint data[];
};

struct TerrainDecalEntry {
    vec4 center_rot;   // x, z, radius, rotation (radians)
    vec4 normal_depth; // shading normal x, z, depth, strength
    vec4 params;       // shoulder, texture index bits, unused, unused
};

layout(buffer_reference, std430) readonly buffer TerrainDecalListBuffer {
    TerrainDecalEntry data[];
};

layout(buffer_reference, std430) readonly buffer TerrainSplatBuffer {
    uint data[];
};

// Root header: heights, nodes, the mesh transform, the micro-decal and splat
// layers and the authored world rectangle the surface is clipped to.
layout(buffer_reference, std430) readonly restrict buffer TerrainRootBuffer {
    TerrainHeightBuffer heights;
    TerrainNodeBuffer nodes;
    vec4 mesh;   // origin.x, origin.z, cell_size, page width
    TerrainDecalBuffer decals;
    uvec2 pad;   // std430 alignment before the trailing vec4
    vec4 decal;  // origin.x, origin.z, resolution, span (metres)
    vec4 bounds; // authored world extent: min x, min z, max x, max z
    vec4 lod;    // x = LOD subdivide ratio, y = base level, z = max level, w = cells
    vec2 lod2;   // x = LOD dither, y = GPU-predicate leaf set active
    TerrainSplatBuffer splat;
    vec4 splat_info;   // origin.x, origin.z, width, height
    vec4 splat_params; // span, active_layer, layer_count, unused
    	TerrainDecalListBuffer decal_list;
    	uvec2 pad3;
    	vec4 decal_list_info; // x = entry count
    	vec4 lighting;    // xyz resolved key radiance, w procedural flag
    	vec4 sky_ambient; // xyz procedural sky ambient, w procedural flag
    	vec4 wind_time;   // xy macro wind, z seconds, w wind speed
    };

layout(push_constant) uniform PushConstants {
    TerrainRootBuffer terrain;
    vec2 eye_xy;
    mat4 viewProj;
    uint vertexCount;
    float eye_z;
    uvec2 pad2;
    vec4 material0; // xyz base colour, w grid spacing (m)
    vec4 material1; // x grid strength, yzw sun dir
} pc;

layout(location = 0) in vec2 v_uv;
layout(location = 1) in vec3 v_world;
layout(location = 2) in vec3 v_normal;
layout(location = 3) flat in float v_lod;
layout(location = 4) in vec3 v_macro_normal;
layout(location = 0) out vec4 out_colour;

uint terrain_decal_texel(int x, int z, int res) {
    int cx = clamp(x, 0, res - 1);
    int cz = clamp(z, 0, res - 1);
    return pc.terrain.decals.data[cz * res + cx];
}

// Bilinear sample of the packed decal layer. Returns (normal.x, normal.z, depth,
// coverage); coverage 0 means "no decal here".
vec4 terrain_decal_sample(vec2 world_xz) {
    float res_f = pc.terrain.decal.z;
    if (res_f <= 0.0) return vec4(0.0);
    float span = max(pc.terrain.decal.w, 1e-6);
    vec2 uv = (world_xz - pc.terrain.decal.xy) / span;
    if (uv.x < 0.0 || uv.x >= 1.0 || uv.y < 0.0 || uv.y >= 1.0) return vec4(0.0);

    int res = int(res_f);
    vec2 p = uv * res_f - 0.5;
    ivec2 i0 = ivec2(floor(p));
    vec2 f = fract(p);
    vec4 c00 = unpackUnorm4x8(terrain_decal_texel(i0.x,     i0.y,     res));
    vec4 c10 = unpackUnorm4x8(terrain_decal_texel(i0.x + 1, i0.y,     res));
    vec4 c01 = unpackUnorm4x8(terrain_decal_texel(i0.x,     i0.y + 1, res));
    vec4 c11 = unpackUnorm4x8(terrain_decal_texel(i0.x + 1, i0.y + 1, res));
    return mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);
}

vec4 terrain_decal_texture(uint packed, vec2 uv) {
    uint ti = packed & 0x00FFFFFFu;
    uint si = packed >> 24u;
    if ((ti & 0x00800000u) != 0u) {
        uint atlas = ti & 0x3FFFu;
        uint layer = (ti >> 14u) & 0xFFu;
        return texture(
            sampler2DArray(bfTextureArrays[nonuniformEXT(atlas)], bfSamplers[nonuniformEXT(si)]),
            vec3(uv, float(layer)));
    }
    return texture(
        sampler2D(bfTextures[nonuniformEXT(ti)], bfSamplers[nonuniformEXT(si)]), uv);
}

// Automatic LOD-invariant macro normal blend for the terrain surface shading.
vec3 terrain_macro_normal(vec3 fine, vec3 macro) {
    vec3 f = dot(fine, fine) > 1e-8 ? normalize(fine) : vec3(0.0, 1.0, 0.0);
    vec3 m = dot(macro, macro) > 1e-8 ? normalize(macro) : f;
    return normalize(mix(f, m, 0.5));
}

uint terrain_splat_texel(ivec2 p) {
    int w = max(int(pc.terrain.splat_info.z), 1);
    int h = max(int(pc.terrain.splat_info.w), 1);
    ivec2 c = clamp(p, ivec2(0), ivec2(w - 1, h - 1));
    int idx = c.y * w + c.x;
    uint word = pc.terrain.splat.data[idx >> 2];
    return (word >> uint((idx & 3) * 8)) & 0xFFu;
}

float terrain_splat_id(vec2 world_xz) {
    if (pc.terrain.splat_info.z <= 0.0) return 0.0;
    vec2 uv = (world_xz - pc.terrain.splat_info.xy) / max(pc.terrain.splat_params.x, 1e-6);
    if (uv.x < 0.0 || uv.x >= 1.0 || uv.y < 0.0 || uv.y >= 1.0) return 0.0;
    return float(terrain_splat_texel(ivec2(uv * pc.terrain.splat_info.zw)));
}

void main() {
    // The clipmap extends past the authored terrain and samples clamped edge
    // heights. Discard those fragments so the surface only covers the authored
    // chunk extent instead of continuing flat to the horizon.
    vec4 bounds = pc.terrain.bounds;
    if (v_world.x < bounds.x || v_world.z < bounds.y ||
        v_world.x > bounds.z || v_world.z > bounds.w) discard;

    vec3 normal = terrain_macro_normal(v_normal, v_macro_normal);

    vec3 base = pc.material0.rgb;

    // World-aligned prototype grid. The fwidth term anti-aliases each line band
    // against its own pixel footprint. A single sample cannot resolve a grid once
    // its cells shrink to a few pixels: both line families then read as a dotted
    // lattice over distant terrain. Band-limit each family by its on-screen
    // period so it fades out while still resolvable; the per-axis fade keeps the
    // still-resolvable family at grazing angles instead of hiding the whole grid.
    float spacing = max(pc.material0.a, 0.001);
    vec2 coord = v_uv / spacing;
    vec2 footprint = max(fwidth(coord), vec2(1e-6)); // cells per pixel
    vec2 line = 1.0 - min(abs(fract(coord - 0.5) - 0.5) / footprint, vec2(1.0));
    vec2 fade = smoothstep(vec2(8.0), vec2(24.0), 1.0 / footprint); // period, px
    float grid = max(line.x * fade.x, line.y * fade.y);
    vec3 colour = mix(base, base * 0.55, clamp(grid * pc.material1.x, 0.0, 1.0));

    // Geometry debug views come from the viewport's view-mode picker. The
    // screen-space / complexity views are resolved by the composite and leave
    // the surface lit. Albedo (3) and Unlit (17) keep the gridded base colour.
    uint dbg = pc.pad2.x;
    if (dbg != 0u && dbg != 19u) {
        if (dbg == 1u)      colour = vec3(1.0);        // Wireframe
        else if (dbg == 2u) colour = normal * 0.5 + 0.5; // Normals
        else if (dbg == 4u) colour = vec3(0.0);        // Metallic (terrain has none)
        else if (dbg == 5u) colour = vec3(1.0);        // Roughness (terrain is flat)
        else if (dbg == 12u) {
            // LOD: a distinct hue per quadtree level so the LOD rings and the
            // dithered transition boundary are directly visible.
            colour = 0.55 + 0.45 * cos(6.2831853 * (v_lod * 0.13 + vec3(0.0, 0.33, 0.67)));
        }
        out_colour = vec4(colour, 1.0);
        return;
    }

    // Micro-decal normal-depth layer: perturb shading only. The encoded normal is
    // a tangent-space XZ offset; coverage scales it so a soft dab fades out.
    vec4 dec = terrain_decal_sample(v_world.xz);
    if (dec.a > 0.001) {
        vec2 dnormal = dec.rg * 2.0 - 1.0;
        normal = normalize(normal + vec3(dnormal.x, 0.0, dnormal.y) * dec.a);
        colour *= 1.0 - dec.b * dec.a * 0.25;
    }

    // Textured-decals list: sample aligned albedo and apply the same shading
    // perturbation. Count is 0 when the instance has no textured marks.
    uint decal_count = uint(pc.terrain.decal_list_info.x + 0.5);
    for (uint di = 0u; di < decal_count; ++di) {
        TerrainDecalEntry e = pc.terrain.decal_list.data[di];
        vec2 centre = e.center_rot.xy;
        float radius = max(e.center_rot.z, 1e-6);
        float rot = e.center_rot.w;
        vec2 d = v_world.xz - centre;
        float cs = cos(rot);
        float sn = sin(rot);
        vec2 local = vec2(d.x * cs + d.y * sn, -d.x * sn + d.y * cs) / radius;
        float d2 = dot(local, local);
        if (d2 >= 1.0) continue;
        float falloff = 1.0 - d2;
        float shoulder = clamp(e.params.x, 0.0, 1.0);
        if (shoulder > 0.0) falloff = pow(falloff, 1.0 - 0.85 * shoulder);
        falloff = falloff * falloff * (3.0 - 2.0 * falloff);
        float w = clamp(e.normal_depth.w, 0.0, 1.0) * falloff;
        if (w <= 0.0) continue;
        uint tex = floatBitsToUint(e.params.y);
        vec4 texel = vec4(1.0, 1.0, 1.0, 1.0);
        if (tex != 0xFFFFFFFFu) texel = terrain_decal_texture(tex, local * 0.5 + 0.5);
        vec2 dn = e.normal_depth.xy;
        normal = normalize(normal + vec3(dn.x, 0.0, dn.y) * w);
        colour = mix(colour, texel.rgb, clamp(w * texel.a, 0.0, 1.0));
        colour *= 1.0 - clamp(e.normal_depth.z, 0.0, 1.0) * w * 0.25;
    }

    // Shared PBR environment/direct lighting. The old display-normalised term
    // ignored sky colour, shadows and the material BRDF, so terrain drifted away
    // from the rest of the map whenever the atmosphere or exposure changed.
    const float PI = 3.14159265;
    float light_scale = uintBitsToFloat(pc.pad2.y);
    if (!(light_scale > 0.0)) light_scale = 1.0;
    float ambient_scale = max(max(light_scale, 0.0), 0.0);
    vec3 viewDir = normalize(vec3(pc.eye_xy.x, pc.eye_xy.y, pc.eye_z) - v_world);
    float NoV = max(dot(normal, viewDir), 1e-4);
    vec3 sunDir = normalize(pc.material1.yzw);
    float NoL = max(dot(normal, sunDir), 0.0);
    float roughness = 0.86;
    float alphaR = roughness * roughness;
    vec3 F0 = vec3(0.04);
    vec3 albedo = colour;

    float a2 = alphaR * alphaR;
    vec3 H = normalize(viewDir + sunDir);
    float NoH = max(dot(normal, H), 0.0);
    float VoH = max(dot(viewDir, H), 0.0);
    float dGGX = a2 / max(PI * pow(NoH * NoH * (a2 - 1.0) + 1.0, 2.0), 1e-7);
    float lambdaV = NoL * sqrt(NoV * NoV * (1.0 - a2) + a2);
    float lambdaL = NoV * sqrt(NoL * NoL * (1.0 - a2) + a2);
    float vis = 0.5 / max(lambdaV + lambdaL, 1e-5);
    vec3 F = F0 + (vec3(1.0) - F0) * pow(1.0 - VoH, 5.0);
    vec3 specDirect = dGGX * vis * F;
    vec3 diffuseDirect = albedo * (vec3(1.0) - F) / PI;
    vec3 sunColour = pc.terrain.lighting.rgb;
    if (dot(sunColour, sunColour) < 1e-6) {
        sunColour = textureLod(bfEnvironment, sunDir, 0.0).rgb;
        if (dot(sunColour, sunColour) < 1e-4) sunColour = vec3(1.0);
        sunColour = min(sunColour, vec3(50.0)) * max(light_scale, 0.0);
    } else {
        sunColour = min(sunColour, vec3(50.0));
    }
    vec3 irradiance = texture(bfIrradiance, normal).rgb * ambient_scale;
    vec3 direct = (diffuseDirect + specDirect) * sunColour * NoL;
    float procedural = step(0.5, pc.terrain.sky_ambient.w);
    vec3 ambient = albedo * irradiance;
    if (procedural > 0.5) {
        ambient = albedo * pc.terrain.sky_ambient.rgb;
    }
    vec3 R = reflect(-viewDir, normal);
    vec3 prefiltered = textureLod(bfEnvironment, R, roughness * 8.0).rgb;
    vec2 ab = texture(bfBrdfLut, vec2(clamp(NoV, 0.001, 1.0), roughness)).rg;
    vec3 specAmbient = prefiltered * (F0 * ab.x + ab.y);
    if (procedural > 0.5) {
        specAmbient = pc.terrain.sky_ambient.rgb * (F0 * ab.x + ab.y);
    }
    colour = direct + ambient + specAmbient;

    // Splatmap view: keep the normal lit surface and add the layer overlay. Base
    // (0 = no splat) stays untouched. The active material layer is highlighted;
    // other material layers read as greyscale shades.
    if (dbg == 19u && pc.terrain.splat_info.z > 0.0) {
        float sid = terrain_splat_id(v_world.xz);
        uint sid_id = uint(sid + 0.5);
        if (sid_id != 0u) {
            uint active_layer = uint(pc.terrain.splat_params.y + 0.5);
            float layers = max(pc.terrain.splat_params.z, 1.0);
            vec3 overlay;
            if (active_layer > 0u && sid_id == active_layer) {
                overlay = vec3(0.25, 0.85, 0.35);
            } else {
                float shade = clamp(float(sid_id - 1u) / max(layers - 2.0, 1.0), 0.0, 1.0);
                overlay = vec3(0.24 + 0.62 * shade);
            }
            colour += overlay * 0.35;
        }
    }

    out_colour = vec4(colour, 1.0);
}
