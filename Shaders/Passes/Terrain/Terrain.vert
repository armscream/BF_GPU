#version 460
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_buffer_reference2 : require

// Terrain surface pass (Render_Domain.Terrain). The CPU publishes a world-anchored
// quadtree (CDLOD): the authored height field plus, per visible leaf, a chunk
// descriptor. This stage derives the world position and normal on the GPU and
// geomorphs a shared edge onto a coarser neighbour so LOD seams never crack.
// The geomorph is a fixed function of the vertex's world grid position, so the
// surface is static while the camera moves (no swimming).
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
    vec4 gp;    // chunk world origin x, z (cells), extent x, z (cells)
    vec4 grid;  // step (cells), cols, rows, unused
    vec4 morph; // morph band (segments), unused, height sample stride (cells), unused
    vec4 page;  // block base (float index), block grid x0, block grid z0, block width
    vec4 hole;  // per-edge coarse neighbour step (cells); 0 = no morph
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

// Height samples live in a per-level block: `base` selects the block and
// `lx`/`lz` are block-local. The block carries a two-sample apron, so normals and
// the morph sample the neighbouring block's real heights at a seam.
float terrain_height(TerrainHeightBuffer h, int base, int width, int lx, int lz) {
    int x = clamp(lx, 0, width - 1);
    int z = clamp(lz, 0, width - 1);
    return h.data[base + z * width + x];
}

// Central-difference normal from the height field. `stride` is the sample
// spacing in block samples; the divisor scales with it so a coarser-scale normal
// has the same slope. The morph uses stride 2 at k=1 so a level boundary's normal
// matches the next level's own normal exactly (same world samples, same divisor),
// which keeps a moving LOD seam invisible instead of showing a shading band.
vec3 terrain_normal(TerrainHeightBuffer h, int base, int width, float cell, int lx, int lz, int stride) {
    int s = max(stride, 1);
    float hl = terrain_height(h, base, width, lx - s, lz);
    float hr = terrain_height(h, base, width, lx + s, lz);
    float hd = terrain_height(h, base, width, lx, lz - s);
    float hu = terrain_height(h, base, width, lx, lz + s);
    float inv = 1.0 / max(2.0 * cell * float(s), 1e-6);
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
    vec3 nrm_fine = terrain_normal(heights, pageBase, width, hcell, lx, lz, 1);

    // CDLOD edge geomorph. A chunk only morphs an edge onto a *coarser* neighbour
    // (node.hole per edge, 0 = none), and only within the last `band` segments.
    // Both the target lattice and the band are functions of the vertex's world
    // grid position, so this never changes as the camera moves: no swimming.
    float band = max(node.morph.x, 1.0);
    float ex_min = (gx - node.gp.x) / step;
    float ex_max = ((node.gp.x + node.gp.z) - gx) / step;
    float ez_min = (gz - node.gp.y) / step;
    float ez_max = ((node.gp.y + node.gp.w) - gz) / step;
    float k = 0.0;
    float target = step;
    if (node.hole.x > 0.5) { float kk = clamp(1.0 - ex_min / band, 0.0, 1.0); if (kk > k) { k = kk; target = node.hole.x; } }
    if (node.hole.y > 0.5) { float kk = clamp(1.0 - ez_min / band, 0.0, 1.0); if (kk > k) { k = kk; target = node.hole.y; } }
    if (node.hole.z > 0.5) { float kk = clamp(1.0 - ex_max / band, 0.0, 1.0); if (kk > k) { k = kk; target = node.hole.z; } }
    if (node.hole.w > 0.5) { float kk = clamp(1.0 - ez_max / band, 0.0, 1.0); if (kk > k) { k = kk; target = node.hole.w; } }
    k = clamp(k, 0.0, 1.0);

    vec3 pos = pos_fine;
    vec3 nrm = nrm_fine;
    if (k > 0.0) {
        // Snap the vertex onto the coarser neighbour's global lattice. Chunk
        // origins are multiples of the target step, so the along-edge coordinate
        // lands exactly on the neighbour's vertices and seals the seam.
        float tstep = max(target, step * 2.0);
        float gxc = floor(gx / tstep + 0.5) * tstep;
        float gzc = floor(gz / tstep + 0.5) * tstep;
        int lxc = (int(gxc) - blockX0) / heightStep;
        int lzc = (int(gzc) - blockZ0) / heightStep;
        vec3 pos_coarse = vec3(
            ox + gxc * cell,
            terrain_height(heights, pageBase, width, lxc, lzc),
            oz + gzc * cell
        );
        // Stride 2 in this chunk's block is one sample of the next coarser level,
        // so at k=1 the boundary normal equals the coarser neighbour's normal.
        vec3 nrm_coarse = terrain_normal(heights, pageBase, width, hcell, lxc, lzc, 2);
        pos = mix(pos_fine, pos_coarse, k);
        nrm = mix(nrm_fine, nrm_coarse, k);
    }

    v_world = pos;
    v_uv = v_world.xz;
    vec3 n = nrm;
    v_normal = dot(n, n) > 1e-8 ? normalize(n) : vec3(0.0, 1.0, 0.0);
    gl_Position = pc.viewProj * vec4(v_world, 1.0);
}
