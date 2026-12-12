#version 460
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_buffer_reference2 : require

// Terrain surface pass (Render_Domain.Terrain). The CPU publishes a clipmap: the
// authored height field plus, per visible level, a uniform grid descriptor and
// node constants; this stage derives the world position and normal on the GPU
// and morphs toward the next coarser grid by distance (CDLOD), so LOD transitions
// have no seam.
// It forwards the interface the Shader Graph emitter targets:
//   location 0: vec2 v_uv     (world XZ, world-aligned)
//   location 1: vec3 v_world
//   location 2: vec3 v_normal (fragment derives the real normal)
//
// PC_Terrain mirrors the host struct in BF_GPU/Debug_View.odin (128 bytes). The
// first slot is a TerrainRootBuffer reference; the generated graph fragment
// declares a same-size buffer reference there and never reads it, so the layout
// stays byte-compatible.

layout(buffer_reference, std430) readonly buffer TerrainHeightBuffer {
    float data[];
};

struct TerrainNode {
    vec4 gp;    // grid x0, grid z0, cells x, cells z
    vec4 grid;  // step (cells), cols, rows, lod
    vec4 morph; // morph band low/high (metres), height sample stride (cells), reserved
    vec4 page;  // block base (float index), block grid x0, block grid z0, block width
};

layout(buffer_reference, std430) readonly buffer TerrainNodeBuffer {
    TerrainNode data[];
};

// Micro-decal normal-depth layer: one packed RGBA8 u32 per texel.
layout(buffer_reference, std430) readonly buffer TerrainDecalBuffer {
    uint data[];
};

// Root header: the buffer references plus the mesh transform constants. The
// decal fields describe the world-space normal-depth layer and `bounds` the
// authored world rectangle (min x, min z, max x, max z) that the fragments clip
// the surface to.
layout(buffer_reference, std430) readonly restrict buffer TerrainRootBuffer {
    TerrainHeightBuffer heights;
    TerrainNodeBuffer nodes;
    vec4 mesh; // origin.x, origin.z, cell_size, clip block width
    TerrainDecalBuffer decals;
    uvec2 pad; // std430 alignment before the trailing vec4
    vec4 decal; // origin.x, origin.z, resolution, span (metres)
    vec4 bounds; // authored world extent: min x, min z, max x, max z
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

layout(location = 0) out vec2 v_uv;
layout(location = 1) out vec3 v_world;
layout(location = 2) out vec3 v_normal;

const float LOD_MORPH_MIN_SPAN = 1e-3;

// Height samples live in a per-level block: `base` selects the block and
// `lx`/`lz` are block-local. The block carries a one-sample apron, so normals and
// the morph sample the neighbouring block's real heights at a seam.
float terrain_height(TerrainHeightBuffer h, int base, int width, int lx, int lz) {
    int x = clamp(lx, 0, width - 1);
    int z = clamp(lz, 0, width - 1);
    return h.data[base + z * width + x];
}

// Central-difference normal from the height field (matches the editor's CPU
// normal bake; the fragment lights from it and the graph reads it unchanged).
vec3 terrain_normal(TerrainHeightBuffer h, int base, int width, float cell, int lx, int lz) {
    float hl = terrain_height(h, base, width, lx - 1, lz);
    float hr = terrain_height(h, base, width, lx + 1, lz);
    float hd = terrain_height(h, base, width, lx, lz - 1);
    float hu = terrain_height(h, base, width, lx, lz + 1);
    float inv = 1.0 / max(2.0 * cell, 1e-6);
    return normalize(vec3((hl - hr) * inv, 1.0, (hd - hu) * inv));
}

void main() {
    TerrainHeightBuffer heights = pc.terrain.heights;
    float cell = pc.terrain.mesh.z;
    float ox = pc.terrain.mesh.x;
    float oz = pc.terrain.mesh.y;

    TerrainNode node = pc.terrain.nodes.data[gl_InstanceIndex];

    // Per-level height-block view: pageBase is the block's absolute float index,
    // page.w the block width, morph.z the sample stride in cells (equal to the
    // level step). One shader serves every level.
    int width = int(node.page.w);
    int pageBase = int(node.page.x);
    int blockX0 = int(node.page.y);
    int blockZ0 = int(node.page.z);
    int heightStep = max(int(node.morph.z), 1);
    float hcell = cell * float(heightStep);

    uint cols = uint(max(node.grid.y, 1.0));
    uint rows = uint(max(node.grid.z, 1.0));
    uint vid = uint(gl_VertexIndex);
    uint i = vid % cols;
    uint j = min(vid / cols, rows - 1u);

    float step = max(node.grid.x, 1.0);
    float nx = node.gp.z;
    float nz = node.gp.w;
    float gx = node.gp.x + min(float(i) * step, nx);
    float gz = node.gp.y + min(float(j) * step, nz);

    int lx = (int(gx) - blockX0) / heightStep;
    int lz = (int(gz) - blockZ0) / heightStep;

    vec3 pos_fine = vec3(
        ox + gx * cell,
        terrain_height(heights, pageBase, width, lx, lz),
        oz + gz * cell
    );
    vec3 nrm_fine = terrain_normal(heights, pageBase, width, hcell, lx, lz);

    // Distance morph toward the next coarser grid: at k = 1 every odd grid
    // vertex snaps onto a coarse vertex, so the shared edge matches the
    // neighbouring coarser node without a crack.
    //
    // The morph factor uses the Chebyshev (square-ring) distance in world XZ, not
    // the Euclidean 3D distance: every point on a level's square boundary then
    // shares one morph factor, so a ring's inner edge and the finer level's outer
    // edge morph by the same amount all the way into the corners. Euclidean
    // distance made corners morph further than edges and opened diagonal cracks.
    //
    // The distance is measured from the live eye so it changes smoothly as the
    // camera moves. The host narrows each band by the clipmap's max centre-to-eye
    // drift, so even though the camera-centred clipmap is snapped to a coarse
    // world quantum, a level boundary is always fully morphed (k = 1) and the
    // next level's inner boundary is always untouched (k = 0). That keeps the
    // seams watertight without having to track the sub-cell eye exactly.
    float dist = max(abs(pos_fine.x - pc.eye_xy.x), abs(pos_fine.z - pc.eye_z));
    float span = max(node.morph.y - node.morph.x, LOD_MORPH_MIN_SPAN);
    float k = clamp((dist - node.morph.x) / span, 0.0, 1.0);

    float coarse = step * 2.0;
    float gxc = node.gp.x + floor((gx - node.gp.x) / coarse) * coarse;
    float gzc = node.gp.y + floor((gz - node.gp.y) / coarse) * coarse;
    int lxc = (int(gxc) - blockX0) / heightStep;
    int lzc = (int(gzc) - blockZ0) / heightStep;

    vec3 pos_coarse = vec3(
        ox + gxc * cell,
        terrain_height(heights, pageBase, width, lxc, lzc),
        oz + gzc * cell
    );
    vec3 nrm_coarse = terrain_normal(heights, pageBase, width, hcell, lxc, lzc);

    v_world = mix(pos_fine, pos_coarse, k);
    v_uv = v_world.xz;
    vec3 n = mix(nrm_fine, nrm_coarse, k);
    v_normal = dot(n, n) > 1e-8 ? normalize(n) : vec3(0.0, 1.0, 0.0);
    gl_Position = pc.viewProj * vec4(v_world, 1.0);
}
