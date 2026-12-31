
// Terrain surface pass (Render_Domain.Terrain). The CPU publishes a world-anchored
// quadtree (CDLOD): the authored height field plus, per visible leaf, a chunk
// descriptor. This stage derives the world position and normal on the GPU.
//
// The geometry is world-fixed in XZ: every vertex keeps the world cell its own LOD
// lattice assigns, so the surface never slides sideways as the camera moves. Only
// Y eases between LODs: a vertex blends from its own lattice sample toward the
// bilinear value of the next-coarser (parent) lattice as the eye recedes, reaching
// the parent exactly when the coarser chunk would take over. That removes the
// discrete one-frame height pop at an LOD switch without the lateral shake of an
// eye-distance XZ morph. Because the weight is a pure function of the vertex's
// shared world position and the parent lattice is the same global grid for every
// chunk of a level, two chunks that touch a vertex compute the same morphed Y
// there, so the morph alone cannot crack a seam. Different LODs are joined by a
// morph-aware per-edge weld (see node.morph): a fine edge follows the coarser
// neighbour's *rendered* (morphed) edge, so the surface stays watertight at every
// camera distance.
// It forwards the interface the Shader Graph emitter targets:
//   location 0: vec2 v_uv     (world XZ, world-aligned)
//   location 1: vec3 v_world
//   location 2: vec3 v_normal (fragment derives the real normal)
//
// PC_Terrain mirrors the host struct in BF_GPU/Debug_View.odin: the root
// header reference plus a scratch pointer to the per-draw camera/material block
// (TerrainParamsBuffer).

// Quads per quadtree leaf along one axis (mirrors TERRAIN_CHUNK_QUADS in
// BF_GPU/Terrain.odin). A split render sub-chunk has fewer vertices but keeps its
// leaf's LOD step and morph extent.
const float TERRAIN_LEAF_QUADS = 32.0;

// Fixed world-cell spacing for the LOD-invariant macro normal. A power of two
// wider than the coarsest typical LOD step so every level samples the same
// world positions.
const float TERRAIN_MACRO_CELLS = 64.0;

layout(buffer_reference, std430) readonly buffer TerrainHeightBuffer {
    float data[];
};

struct TerrainNode {
    vec4 gp;    // chunk world origin x, z (cells), extent x, z (cells)
    vec4 grid;  // step (cells), vertex cols (segments + 1), vertex rows (segments + 1), unused
    vec4 morph; // per-edge coarser-neighbour step (cells): -X, +X, -Z, +Z; 0 = none
    vec4 page;  // block base (float index), block grid x0, block grid z0, block width
    // Coarse-neighbour perpendicular context per edge (-X, +X, -Z, +Z): low byte =
    // negative perpendicular coarser-neighbour level, high byte = positive.
    vec4 weld;
};

layout(buffer_reference, std430) readonly buffer TerrainNodeBuffer {
    TerrainNode data[];
};

// Micro-decal normal-depth layer: one packed RGBA8 u32 per texel.
layout(buffer_reference, std430) readonly buffer TerrainDecalBuffer {
    uint data[];
};

// Terrain splat layer: one greyscale layer id byte per texel.
layout(buffer_reference, std430) readonly buffer TerrainSplatBuffer {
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
    vec4 lod; // x = LOD subdivide ratio, y = base level, z = max level, w = cells
    vec2 lod2; // x = LOD dither, y = GPU-predicate leaf set active
    TerrainSplatBuffer splat;
    vec4 splat_info;   // origin.x, origin.z, width, height
    vec4 splat_params; // span, active_layer, layer_count, unused
};

layout(buffer_reference, std430) readonly restrict buffer TerrainParamsBuffer {
    vec2 eye_xy;
    float eye_z;
    uint debug_view;
    mat4 viewProj;
    vec4 material0; // xyz base colour, w grid spacing (m)
    vec4 material1; // x grid strength, yzw sun dir
};

layout(push_constant) uniform PushConstants {
    TerrainRootBuffer terrain;
    TerrainParamsBuffer params;
} pc;

layout(location = 0) out vec2 v_uv;
layout(location = 1) out vec3 v_world;
#ifndef BF_TERRAIN_SHADOW
layout(location = 2) out vec3 v_normal;
// Quadtree level (0 = finest) for the LOD debug view; constant per chunk.
layout(location = 3) flat out float v_lod;
// LOD-invariant large-scale terrain normal derived from the height field.
layout(location = 4) out vec3 v_macro_normal;
#endif

// block_ring_index maps a block-local sample index to its physical slot in the
// per-level ring buffer.
int block_ring_index(int i, int width) {
    int m = i % width;
    return m < 0 ? m + width : m;
}

// Height samples live in a per-level ring block: `base` selects the block, `rx`/`rz`
// are its physical ring offsets, and `lx`/`lz` are block-local (unwrapped) indices.
// The block covers the whole LOD reach plus an apron, so a valid leaf never needs a
// clamped edge.
float terrain_height(TerrainHeightBuffer h, int base, int width, int rx, int rz, int lx, int lz) {
    int x = block_ring_index(lx + rx, width);
    int z = block_ring_index(lz + rz, width);
    return h.data[base + z * width + x];
}

// Planar (XZ) distance, in world cells, from the eye to a vertex at (gx, gz). The
// LOD weight is keyed to the *vertex* position (not the chunk), so two chunks that
// share a vertex derive the same weight there and the morph cannot crack a seam.
float vertex_dist_cells(vec2 eye_cell, float gx, float gz) {
    float dx = gx - eye_cell.x;
    float dz = gz - eye_cell.y;
    return sqrt(dx * dx + dz * dz);
}

// Morph weight in [0,1]: 0 while the vertex is within a level's subdivision
// distance, ramping to 1 at twice that distance, which is exactly when the
// next-coarser chunk takes over. The surface is fully settled onto the parent
// lattice at the LOD switch, so the switch shows no height pop.
float morph_weight(float dist_cells, float extent_cells, float subdivide) {
    if (subdivide <= 0.0) return 0.0;
    float subdist = subdivide * max(extent_cells, 1.0);
    return clamp((dist_cells - subdist) / subdist, 0.0, 1.0);
}

// Bilinear sample of the height field on a lattice of `spacing` world cells (a
// multiple of the block stride). The parent (2*step) and grandparent (2*coarse)
// lattices are both expressed in the current level's block, which samples finer.
float sample_lattice_bilinear(
    TerrainHeightBuffer h, int base, int width, int rx, int rz, int blockX0, int blockZ0,
    int heightStep, float gx, float gz, float spacing)
{
    float x0 = floor(gx / spacing) * spacing;
    float z0 = floor(gz / spacing) * spacing;
    float tx = (gx - x0) / spacing;
    float tz = (gz - z0) / spacing;
    int lx0 = (int(x0) - blockX0) / heightStep;
    int lz0 = (int(z0) - blockZ0) / heightStep;
    int lx1 = (int(x0 + spacing) - blockX0) / heightStep;
    int lz1 = (int(z0 + spacing) - blockZ0) / heightStep;
    float h00 = terrain_height(h, base, width, rx, rz, lx0, lz0);
    float h10 = terrain_height(h, base, width, rx, rz, lx1, lz0);
    float h01 = terrain_height(h, base, width, rx, rz, lx0, lz1);
    float h11 = terrain_height(h, base, width, rx, rz, lx1, lz1);
    return mix(mix(h00, h10, tx), mix(h01, h11, tx), tz);
}

// Rendered Y of a single coarse-neighbour lattice vertex at (ex, ez): the coarse
// chunk eases from its own lattice sample toward the next-coarser lattice with the
// same per-vertex weight, so targeting this value makes a fine welded edge lie
// exactly on the coarse neighbour's *rendered* (morphed) edge at every distance.
float coarse_vertex_y(
    TerrainHeightBuffer h, int base, int width, int rx, int rz, int blockX0, int blockZ0,
    int heightStep, float ex, float ez, float cs, float coarse_extent,
    vec2 eye_cell, float subdivide)
{
    float raw = terrain_height(h, base, width, rx, rz,
        (int(ex) - blockX0) / heightStep, (int(ez) - blockZ0) / heightStep);
    float k = morph_weight(vertex_dist_cells(eye_cell, ex, ez), coarse_extent, subdivide);
    float parent = sample_lattice_bilinear(
        h, base, width, rx, rz, blockX0, blockZ0, heightStep, ex, ez, 2.0 * cs);
    return mix(raw, parent, k);
}

// Morphed height on an edge that runs along Z at a fixed world X, sampled on the
// coarser neighbour's lattice of size `cs` (world cells) and interpolated between
// its two rendered vertices. Watertight against the coarse neighbour at any eye
// distance because it repeats the coarse chunk's own morph.
float weld_edge_x(
    TerrainHeightBuffer h, int base, int width, int rx, int rz, int blockX0, int blockZ0,
    int heightStep, float edgeX, float alongZ, float cs, float coarse_extent,
    vec2 eye_cell, float subdivide)
{
    float z0 = floor(alongZ / cs) * cs;
    float z1 = z0 + cs;
    float h0 = coarse_vertex_y(h, base, width, rx, rz, blockX0, blockZ0, heightStep,
        edgeX, z0, cs, coarse_extent, eye_cell, subdivide);
    float h1 = coarse_vertex_y(h, base, width, rx, rz, blockX0, blockZ0, heightStep,
        edgeX, z1, cs, coarse_extent, eye_cell, subdivide);
    return mix(h0, h1, (alongZ - z0) / cs);
}

// Edge that runs along X at a fixed world Z (see weld_edge_x).
float weld_edge_z(
    TerrainHeightBuffer h, int base, int width, int rx, int rz, int blockX0, int blockZ0,
    int heightStep, float alongX, float edgeZ, float cs, float coarse_extent,
    vec2 eye_cell, float subdivide)
{
    float x0 = floor(alongX / cs) * cs;
    float x1 = x0 + cs;
    float h0 = coarse_vertex_y(h, base, width, rx, rz, blockX0, blockZ0, heightStep,
        x0, edgeZ, cs, coarse_extent, eye_cell, subdivide);
    float h1 = coarse_vertex_y(h, base, width, rx, rz, blockX0, blockZ0, heightStep,
        x1, edgeZ, cs, coarse_extent, eye_cell, subdivide);
    return mix(h0, h1, (alongX - x0) / cs);
}

// Coarse-neighbour perpendicular context for edge `e` (0 -X, 1 +X, 2 -Z, 3 +Z)
// packed into node.weld: low byte = negative perpendicular level, high byte =
// positive perpendicular level.
uint terrain_edge_meta(vec4 weld, int e) {
    float v = e == 0 ? weld.x : (e == 1 ? weld.y : (e == 2 ? weld.z : weld.w));
    return uint(v + 0.5);
}

// coarse_rendered_edge returns the height the coarse neighbour across a welded
// edge actually renders at (edge_coord, along). Boundary vertices only take welds
// from the edge they lie on, so the neighbour's perpendicular weld only reaches its
// boundary at the exact leaf corner; `meta` packs, per endpoint, the perpendicular
// weld level (low nibble) and the terminal corner chain level (high nibble), and is
// applied only at that corner endpoint. At a multi-level corner the weld chain
// converges to the terminal leaf's morphed lattice vertex.
float coarse_rendered_edge(
    TerrainHeightBuffer h, int base, int width, int rx, int rz, int blockX0, int blockZ0,
    int hstep, float edge_coord, float along, float midpoint_along, float cs, uint meta,
    bool vertical, vec2 eye_cell, float subdivide
) {
    float base_y = vertical
        ? weld_edge_x(h, base, width, rx, rz, blockX0, blockZ0, hstep, edge_coord, along, cs, cs * TERRAIN_LEAF_QUADS, eye_cell, subdivide)
        : weld_edge_z(h, base, width, rx, rz, blockX0, blockZ0, hstep, along, edge_coord, cs, cs * TERRAIN_LEAF_QUADS, eye_cell, subdivide);
    float side_c = cs * TERRAIN_LEAF_QUADS;
    float origin_c = floor(midpoint_along / side_c) * side_c;
    uint neg_b = meta & 0xFFu;
    uint pos_b = (meta >> 8u) & 0xFFu;
    uint neg_lvl = neg_b & 0xFu;
    uint neg_term = (neg_b >> 4u) & 0xFu;
    uint pos_lvl = pos_b & 0xFu;
    uint pos_term = (pos_b >> 4u) & 0xFu;
    float cw[2];
    float ccs[2];
    float chh[2];
    int nc = 0;
    if (neg_lvl > 0u) {
        float d = float(1u << neg_lvl);
        // The coarse neighbour's own perpendicular weld only reaches its boundary
        // edge at the exact leaf corner (boundary vertices ignore cross-edge bands),
        // so don't smear it along the edge.
        float w = abs(along - origin_c) <= 1e-3 ? 1.0 : 0.0;
        if (w > 0.0) {
            uint tl = max(neg_term, neg_lvl);
            float ts = float(1u << tl);
            float cx = vertical ? edge_coord : origin_c;
            float cz = vertical ? origin_c : edge_coord;
            cw[nc] = w; ccs[nc] = d;
            chh[nc] = coarse_vertex_y(h, base, width, rx, rz, blockX0, blockZ0, hstep,
                cx, cz, ts, ts * TERRAIN_LEAF_QUADS, eye_cell, subdivide);
            nc++;
        }
    }
    if (pos_lvl > 0u) {
        float d = float(1u << pos_lvl);
        float w = abs(along - (origin_c + side_c)) <= 1e-3 ? 1.0 : 0.0;
        if (w > 0.0) {
            uint tl = max(pos_term, pos_lvl);
            float ts = float(1u << tl);
            float corner_along = origin_c + side_c;
            float cx = vertical ? edge_coord : corner_along;
            float cz = vertical ? corner_along : edge_coord;
            cw[nc] = w; ccs[nc] = d;
            chh[nc] = coarse_vertex_y(h, base, width, rx, rz, blockX0, blockZ0, hstep,
                cx, cz, ts, ts * TERRAIN_LEAF_QUADS, eye_cell, subdivide);
            nc++;
        }
    }
    if (nc > 0) {
        int pi = 0;
        for (int i = 1; i < nc; ++i) {
            if (cw[i] > cw[pi] + 1e-6 || (abs(cw[i] - cw[pi]) <= 1e-6 && ccs[i] < ccs[pi])) pi = i;
        }
        int si = -1;
        for (int i = 0; i < nc; ++i) {
            if (i == pi || ccs[i] <= ccs[pi]) continue;
            if (si < 0 || ccs[i] > ccs[si] || (ccs[i] == ccs[si] && cw[i] > cw[si])) si = i;
        }
        float target = chh[pi];
        if (si >= 0) target = mix(chh[pi], chh[si], cw[si]);
        base_y = mix(base_y, target, cw[pi]);
    }
    return base_y;
}

// Central-difference normal from the height field. `stride` is the sample
// spacing in block samples; the divisor scales with it so a coarser-scale normal
// has the same slope. The morph uses stride 2 at k=1 so a level boundary's normal
// matches the next level's own normal exactly (same world samples, same divisor),
// which keeps a moving LOD seam invisible instead of showing a shading band.
#ifndef BF_TERRAIN_SHADOW
vec3 terrain_normal(TerrainHeightBuffer h, int base, int width, int rx, int rz, float cell, int lx, int lz, int stride) {
    int s = max(stride, 1);
    float hl = terrain_height(h, base, width, rx, rz, lx - s, lz);
    float hr = terrain_height(h, base, width, rx, rz, lx + s, lz);
    float hd = terrain_height(h, base, width, rx, rz, lx, lz - s);
    float hu = terrain_height(h, base, width, rx, rz, lx, lz + s);
    float inv = 1.0 / max(2.0 * cell * float(s), 1e-6);
    return normalize(vec3((hl - hr) * inv, 1.0, (hd - hu) * inv));
}

// LOD-invariant macro normal: a central difference of the height field at a
// fixed world-cell spacing. Local indices clamp to the level block so the ring
// window never wraps; every LOD samples the same world positions.
vec3 terrain_macro_normal(
    TerrainHeightBuffer h, int base, int width, int rx, int rz,
    float hcell, int lx, int lz, float level_step_cells
) {
    int s = max(int(floor(TERRAIN_MACRO_CELLS / max(level_step_cells, 1.0) + 0.5)), 1);
    int cx = clamp(lx, 0, width - 1);
    int cz = clamp(lz, 0, width - 1);
    int xl = max(cx - s, 0);
    int xr = min(cx + s, width - 1);
    int zd = max(cz - s, 0);
    int zu = min(cz + s, width - 1);
    float hl = terrain_height(h, base, width, rx, rz, xl, cz);
    float hr = terrain_height(h, base, width, rx, rz, xr, cz);
    float hd = terrain_height(h, base, width, rx, rz, cx, zd);
    float hu = terrain_height(h, base, width, rx, rz, cx, zu);
    float dx = max(float(xr - xl) * hcell, 1e-6);
    float dz = max(float(zu - zd) * hcell, 1e-6);
    return normalize(vec3((hl - hr) / dx, 1.0, (hd - hu) / dz));
}
#endif

void main() {
    TerrainHeightBuffer heights = pc.terrain.heights;
    float cell = pc.terrain.mesh.z;
    float ox = pc.terrain.mesh.x;
    float oz = pc.terrain.mesh.y;

    TerrainNode node = pc.terrain.nodes.data[gl_InstanceIndex];

    // Per-level height-block view: pageBase is the block's absolute float index,
    // page.w the block width, grid.x the sample stride in cells (equal to the level
    // step). One shader serves every level.
    int width = int(node.page.w);
    int pageBase = int(node.page.x);
    int blockX0 = int(node.page.y);
    int blockZ0 = int(node.page.z);
    // grid.w packs the block's physical ring offsets: ring_x + ring_z * width.
    int ringPacked = int(node.grid.w);
    int ringZ = ringPacked / max(width, 1);
    int ringX = ringPacked - ringZ * max(width, 1);
    int heightStep = max(int(node.grid.x), 1);
    float hcell = cell * float(heightStep);

    uint cols = uint(max(node.grid.y, 1.0));
    uint rows = uint(max(node.grid.z, 1.0));
    uint vid = uint(gl_VertexIndex);
    uint i = vid % cols;
    uint j = min(vid / cols, rows - 1u);

    float step = max(node.grid.x, 1.0);
    float nx = node.gp.z;
    float nz = node.gp.w;
    float gx_raw = node.gp.x + min(float(i) * step, nx);
    float gz_raw = node.gp.y + min(float(j) * step, nz);

    // Morph-aware weld steps (world cells) per edge: -X, +X, -Z, +Z (0 = none).
    float wnx = node.morph.x;
    float wpx = node.morph.y;
    float wnz = node.morph.z;
    float wpz = node.morph.w;

    // Snap a welded boundary vertex onto the coarser neighbour's lattice *along*
    // the edge. The fine and coarse edges then share segment endpoints, so the
    // rasterizer derives identical edge equations on both sides and the FP
    // T-junction hairline cannot open. Snapping is only tangential (across-edge
    // X/Z stays put) and only for vertices exactly on a welded edge; corners are
    // already on the coarse lattice so they do not move.
    float gx = gx_raw;
    float gz = gz_raw;
    if (wnx > 0.0 && i == 0u)        gz = floor(gz / wnx + 0.5) * wnx;
    if (wpx > 0.0 && i == cols - 1u) gz = floor(gz / wpx + 0.5) * wpx;
    if (wnz > 0.0 && j == 0u)        gx = floor(gx / wnz + 0.5) * wnz;
    if (wpz > 0.0 && j == rows - 1u) gx = floor(gx / wpz + 0.5) * wpz;

    int lx = (int(gx) - blockX0) / heightStep;
    int lz = (int(gz) - blockZ0) / heightStep;

    vec3 pos_fine = vec3(
        ox + gx * cell,
        terrain_height(heights, pageBase, width, ringX, ringZ, lx, lz),
        oz + gz * cell
    );
#ifndef BF_TERRAIN_SHADOW
    vec3 nrm_fine = terrain_normal(heights, pageBase, width, ringX, ringZ, hcell, lx, lz, 1);
    vec3 nrm_macro = terrain_macro_normal(heights, pageBase, width, ringX, ringZ, hcell, lx, lz, heightStep);
#endif

    // Height-only geomorph. The eye and the LOD subdivide ratio come from the root
    // header; the vertex keeps its XZ (world-fixed) and eases its Y from its own
    // lattice sample toward the parent lattice's bilinear value. The leaf extent is
    // TERRAIN_LEAF_QUADS * step cells even when this render chunk is a split sub-chunk
    // of that leaf, so `subdist = subdivide * extent` matches the CPU's leaf-based LOD
    // distance exactly. The world is Y-up, so the planar (XZ) eye is
    // (eye_xy.x, eye_z): the push constant packs (eye.x, eye.y) + eye.z.
    float subdivide = pc.terrain.lod.x;
    vec2 eye_world = vec2(pc.params.eye_xy.x, pc.params.eye_z);
    vec2 eye_cell = (eye_world - vec2(ox, oz)) / cell;
    float sz = max(step, 1.0) * TERRAIN_LEAF_QUADS;
    float k_own = morph_weight(vertex_dist_cells(eye_cell, gx, gz), sz, subdivide);

    vec3 pos = pos_fine;
#ifndef BF_TERRAIN_SHADOW
    vec3 nrm = nrm_fine;
#endif
    if (k_own > 0.0) {
        float y_parent = sample_lattice_bilinear(
            heights, pageBase, width, ringX, ringZ, blockX0, blockZ0, heightStep, gx, gz, 2.0 * step);
        pos.y = mix(pos_fine.y, y_parent, k_own);
#ifndef BF_TERRAIN_SHADOW
        // Ease the normal toward the parent spacing by the same weight so the shading
        // tracks the morphed surface instead of creasing at the switch.
        vec3 nrm_parent = terrain_normal(heights, pageBase, width, ringX, ringZ, hcell, lx, lz, 2);
        nrm = mix(nrm_fine, nrm_parent, k_own);
#endif
    }

    // Morph-aware seam weld. A chunk whose neighbour across an edge is coarser
    // drops that edge onto the coarse neighbour's *rendered* (morphed) edge, so the
    // shared edge stays watertight at every camera distance. Distances use the
    // pre-snap coordinates so a vertex snapped toward a perpendicular edge cannot
    // pick up a spurious full weld on that other edge.
    if (wnx > 0.0 || wpx > 0.0 || wnz > 0.0 || wpz > 0.0) {
        float q = TERRAIN_LEAF_QUADS;
        float dnx = gx_raw - node.gp.x;
        float dpx = (node.gp.x + node.gp.z) - gx_raw;
        float dnz = gz_raw - node.gp.y;
        float dpz = (node.gp.y + node.gp.w) - gz_raw;
        // A vertex on a chunk boundary edge is shared with the neighbour across that
        // edge (or with a sibling sub-chunk), which does not know about welds on the
        // other edges. Only let the edge a boundary vertex actually lies on deform it;
        // private interior vertices keep the full band blend.
        bool on_xn = i == 0u;
        bool on_xp = i == cols - 1u;
        bool on_zn = j == 0u;
        bool on_zp = j == rows - 1u;
        bool on_boundary = on_xn || on_xp || on_zn || on_zp;

        // Gather every weld edge this vertex falls in the band of: its weight toward
        // that edge, the coarse neighbour's step (world cells), and the coarse
        // neighbour's rendered edge height here.
        float cw[4], ccs[4], chh[4];
        int nc = 0;
        if (wnx > 0.0 && (on_xn || !on_boundary)) {
            float w = clamp(1.0 - dnx / wnx, 0.0, 1.0);
            if (w > 0.0) {
                cw[nc] = w; ccs[nc] = wnx;
                chh[nc] = coarse_rendered_edge(heights, pageBase, width, ringX, ringZ, blockX0, blockZ0, heightStep,
                    node.gp.x, gz, node.gp.y + node.gp.w * 0.5, wnx, terrain_edge_meta(node.weld, 0), true, eye_cell, subdivide);
                nc++;
            }
        }
        if (wpx > 0.0 && (on_xp || !on_boundary)) {
            float w = clamp(1.0 - dpx / wpx, 0.0, 1.0);
            if (w > 0.0) {
                cw[nc] = w; ccs[nc] = wpx;
                chh[nc] = coarse_rendered_edge(heights, pageBase, width, ringX, ringZ, blockX0, blockZ0, heightStep,
                    node.gp.x + node.gp.z, gz, node.gp.y + node.gp.w * 0.5, wpx, terrain_edge_meta(node.weld, 1), true, eye_cell, subdivide);
                nc++;
            }
        }
        if (wnz > 0.0 && (on_zn || !on_boundary)) {
            float w = clamp(1.0 - dnz / wnz, 0.0, 1.0);
            if (w > 0.0) {
                cw[nc] = w; ccs[nc] = wnz;
                chh[nc] = coarse_rendered_edge(heights, pageBase, width, ringX, ringZ, blockX0, blockZ0, heightStep,
                    node.gp.y, gx, node.gp.x + node.gp.z * 0.5, wnz, terrain_edge_meta(node.weld, 2), false, eye_cell, subdivide);
                nc++;
            }
        }
        if (wpz > 0.0 && (on_zp || !on_boundary)) {
            float w = clamp(1.0 - dpz / wpz, 0.0, 1.0);
            if (w > 0.0) {
                cw[nc] = w; ccs[nc] = wpz;
                chh[nc] = coarse_rendered_edge(heights, pageBase, width, ringX, ringZ, blockX0, blockZ0, heightStep,
                    node.gp.y + node.gp.w, gx, node.gp.x + node.gp.z * 0.5, wpz, terrain_edge_meta(node.weld, 3), false, eye_cell, subdivide);
                nc++;
            }
        }

        if (nc > 0) {
            // Primary weld = the strongest-weighted edge (the edge this vertex sits
            // on). On a tie prefer the finer coarse step. The target already includes
            // the coarse neighbour's own perpendicular corner weld (coarse_rendered_edge), so
            // no secondary blend is needed here.
            int pi = 0;
            for (int i = 1; i < nc; ++i) {
                if (cw[i] > cw[pi] + 1e-6 || (abs(cw[i] - cw[pi]) <= 1e-6 && ccs[i] < ccs[pi])) pi = i;
            }
            float pw = cw[pi];
            float target = chh[pi];
            pos.y = mix(pos.y, target, pw);
#ifndef BF_TERRAIN_SHADOW
            // Match the coarse neighbour's shading along the welded edge too: sample
            // the normal at the primary edge's coarse spacing (stride = cs / step)
            // and blend by the same weight. At the edge (w = 1) this is exactly the
            // coarse chunk's normal, so the LOD seam shows no lighting crease.
            if (pw > 0.0 && ccs[pi] > 0.0) {
                int nstride = max(int(ccs[pi] / step + 0.5), 1);
                vec3 nrm_coarse = terrain_normal(heights, pageBase, width, ringX, ringZ, hcell, lx, lz, nstride);
                nrm = mix(nrm, nrm_coarse, pw);
            }
#endif
        }
    }

    v_world = pos;
#ifndef BF_TERRAIN_SHADOW
    v_uv = v_world.xz;
    v_lod = log2(max(node.grid.x, 1.0));
    v_macro_normal = nrm_macro;
    vec3 n = nrm;
    v_normal = dot(n, n) > 1e-8 ? normalize(n) : vec3(0.0, 1.0, 0.0);
#endif
    gl_Position = pc.params.viewProj * vec4(v_world, 1.0);
}
