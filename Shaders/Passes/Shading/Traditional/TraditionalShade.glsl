// Shared fragment body for Traditional.frag and TraditionalEarly.frag (the
// depth-write-off / depth-prepass shading pipelines force early fragment tests
// so covered fragments are rejected before the heavy PCSS/IBL shader runs).
#include "../../../Includes/Core.glsl"
#include "../../../Includes/Common/Visibility.glsl"
#include "../../../Includes/Common/FrameGlobalContext.glsl"
#include "../../../Includes/Common/Camera.glsl"
#include "../../../Includes/Common/Material.glsl"
#include "../../../Includes/Common/ShadowCascade.glsl"
#include "../../../Includes/Utils/LodFade.glsl"
#include "../../../Includes/Utils/FoliageEdge.glsl"
// Shared BRDF / light loop / IBL / SSS and the push-constant + static sampler
// declarations. Material-graph shaders link the same header so their lighting
// matches this standard material path exactly.
#include "../../../Includes/Common/GeometryLighting.glsl"

layout(location = 0) in vec3 inNormal;
layout(location = 1) in vec4 inTangent;
layout(location = 2) in vec2 inUV;
layout(location = 3) in flat uvec3 inId;
layout(location = 4) in vec3 inWorldPos;
layout(location = 5) in flat uint inLodFade;
layout(location = 6) in float inHidden;
layout(location = 7) in float inFoliageFade;
layout(location = 8) in float inFoliageInterior;
layout(location = 9) flat in uint inFoliageCard;
layout(location = 10) in vec3 inFoliageAnchor;

layout(location = 0) out vec4 outColor;

#ifdef BF_EARLY_FRAGMENT_TESTS
layout(early_fragment_tests) in;
#endif

// Virtual-texture page state, assigned once per fragment from the frame
// context. A zero page-table address leaves the whole path off, so static
// materials sample exactly as before.
VtPageTableBuffer gVtPageTable;
VtResidencyBuffer gVtResidency;
VtFeedbackBuffer gVtFeedback;
bool gVtActive = false;

// vt_mip_dimension returns the texel size of a mip level, clamped to 1.
uint vt_mip_dimension(uint base, uint mip) {
    return max(base >> mip, 1u);
}

// vt_page_resident tests one mip-0 page bit in the shared residency buffer.
bool vt_page_resident(VtPageState st, uint tileX, uint tileY) {
    if (st.tilesX == 0u) return false;
    uint index = tileY * st.tilesX + tileX;
    uint word = st.residencyBase + (index >> 5u);
    return (gVtResidency.data[word] & (1u << (index & 31u))) != 0u;
}

// vt_request_mip0_page appends one mip-0 page request for the fragment's UV.
// Only every 4th fragment in each axis appends, which spreads requests across
// the silhouette instead of flooding the buffer from one pixel run.
void vt_request_mip0_page(uint texIndex, uint tileX, uint tileY) {
    if ((uint(gl_FragCoord.x) & 3u) != 0u || (uint(gl_FragCoord.y) & 3u) != 0u) return;
    if (!BF_BUFFER_PRESENT(gVtFeedback)) return;

    uint slot = atomicAdd(gVtFeedback.data[0], 1u);
    if (slot >= gVtFeedback.data[1]) return;
    uint base = 4u + slot * 4u;
    gVtFeedback.data[base + 0u] = texIndex;
    gVtFeedback.data[base + 1u] = 0u;
    gVtFeedback.data[base + 2u] = tileX;
    gVtFeedback.data[base + 3u] = tileY;
}

// Diagnostic A/B for the bindless material-texture path. When the bypass flag
// is set, return the caller's neutral constant instead of fetching through the
// runtime descriptor arrays. Material scalar factors, the BRDF and the light
// loop stay identical, so the GPU pass delta is attributable to bindless
// indirection (Appendix B: BF_GPU_BINDLESS_AB).
vec4 sample_material_texture_ab(uint packedValue, vec2 uv, vec4 bypassValue) {
    if ((pc.shadingFlags & BF_SHADING_BINDLESS_BYPASS) != 0u) {
        return bypassValue;
    }

    // Virtual-texture fetch: sample mip 0 only where its pages are resident,
    // request the missing pages, and fall back to mip 1 for the rest.
    if (gVtActive && !PACKED_IS_ATLAS(packedValue)) {
        uint texIndex = UNPACK_TEXTURE_ID(packedValue);
        VtPageState st = gVtPageTable.data[texIndex];
        if (st.textureId != INVALID_INDEX) {
            vec2 texel = vec2(float(st.width), float(st.height));
            vec2 dx = dFdx(uv) * texel;
            vec2 dy = dFdy(uv) * texel;
            float lod = max(0.5 * log2(max(dot(dx, dx), dot(dy, dy))), 0.0);
            float maxLod = float(max(st.mipCount, 1u) - 1u);
            float sampleLod = lod;

            // Trilinear at lod < 1 touches mip 0, so only then do the pages matter.
            if (lod < 1.0) {
                vec2 grid = vec2(float(st.width), float(st.height));
                vec2 p = clamp(uv, vec2(0.0), vec2(0.9999999)) * grid;
                vec2 ts = vec2(float(max(st.tileWidth, 1u)), float(max(st.tileHeight, 1u)));
                vec2 lo = max(p - 1.0, vec2(0.0));
                vec2 hi = min(p + 1.0, grid - 1.0);
                uvec2 tlo = uvec2(lo / ts);
                uvec2 thi = uvec2(hi / ts);

                bool has_bits = st.tilesX != 0u && BF_BUFFER_PRESENT(gVtResidency);
                bool resident;
                if (has_bits) {
                    // The bilinear footprint can cross a page seam; require the
                    // pages it touches.
                    resident = vt_page_resident(st, tlo.x, tlo.y) &&
                               vt_page_resident(st, thi.x, tlo.y) &&
                               vt_page_resident(st, tlo.x, thi.y) &&
                               vt_page_resident(st, thi.x, thi.y);
                } else {
                    resident = st.lodFloor == 0u;
                }

                if (!resident) {
                    sampleLod = max(lod, 1.0);
                    uvec2 tile = uvec2(p / ts);
                    vt_request_mip0_page(texIndex, tile.x, tile.y);
                }
            }

            uint samplerIndex = UNPACK_SAMPLER_ID(packedValue);
            return textureLod(
                sampler2D(bfTextures[nonuniformEXT(texIndex)], bfSamplers[nonuniformEXT(samplerIndex)]),
                uv, clamp(sampleLod, 0.0, maxLod));
        }
    }

    return SAMPLE_MATERIAL_TEXTURE(packedValue, uv);
}

// Auto-exposure moved to the composite pass; this pass writes scene-referred
// linear radiance into the HDR target.

void main() {
    if (inHidden > 0.0) discard;
    // Read the frame context through the push-constant buffer reference instead
    // of copying the whole (1.5 KB) FrameGlobalContext into registers per
    // fragment. Only the accessed fields are loaded.
    FrameContextBuffer ctxRef = pc.frameGlobalContextBufferAddr;
    // Dithered LOD transition: the depth prepass applies the identical test, so
    // the level that won a pixel's depth is also the one shaded here.
    if (bf_lod_fade_discard(inLodFade, gl_FragCoord.xy)) discard;
    // Near-camera leaf-card dissolve plus the grazing-angle edge dissolve.
    float foliageFade = inFoliageFade;
    if (inFoliageCard != 0u) {
        uint fadeCam = ctxRef.data.activeCameraDense;
        if (fadeCam != INVALID_INDEX) {
            vec3 fadeEye = (ctxRef.data.cameraBufferAddr).data[fadeCam].eye.xyz;
            foliageFade *= bf_foliage_grazing_fade(inWorldPos, fadeEye);
        }
    }
    if (bf_foliage_fade_discard(foliageFade, inFoliageAnchor)) discard;

    uint entity  = UNPACK_VISIBILITY_ENTITY(inId.x);
    uint payload = inId.z;

    float r = float((entity * 1664525u + 1013904223u) & 0xFFu) / 255.0;
    float g = float((entity * 22695477u + 1u) & 0xFFu) / 255.0;
    float b = float((payload * 134775813u + 1u) & 0xFFu) / 255.0;

    uint material_id = inId.y;
    bool transparent_pass = pc.materialRenderType == 2u;
    if (material_id == INVALID_INDEX) {
        if (transparent_pass) discard;
        outColor = vec4(vec3(r, g, b) * 0.8, 1.0);
        return;
    }

    // Read the frame context through the push-constant buffer reference instead
    // of copying the whole (1.5 KB) FrameGlobalContext into registers per
    // fragment. Only the accessed fields are loaded.
    gVtActive = bf_buffer_present(uvec2(ctxRef.data.vtPageTableBufferAddr));
    gVtPageTable = ctxRef.data.vtPageTableBufferAddr;
    gVtResidency = ctxRef.data.vtResidencyBufferAddr;
    gVtFeedback = ctxRef.data.vtFeedbackBufferAddr;
    Material mat = GET_MATERIAL(ctxRef.data.materialBufferAddr, material_id);
    vec2 uv = inUV * mat.uvScale;

    // Opaque/alpha-tested geometry renders in the depth-writing pass;
    // transparent geometry renders in the depth-write-off blended pass that
    // runs after it. Each pass discards the other class so no geometry is
    // shaded twice into the same pixel.
    if (IS_TRANSPARENT(mat) != transparent_pass) discard;

    vec4 albedo = mat.color;
    if (HAS_ALBEDO_TEX(mat)) {
        albedo *= sample_material_texture_ab(mat.albedoTexture, uv, vec4(1.0));
    }
    float alpha = HAS_ALBEDO_TEX(mat) ? albedo.a : mat.color.a;

    // Opt-in alpha-to-coverage: only materials that request it (and MSAA is
    // active) feed the fragment's alpha into the sample mask instead of a hard
    // 0.5 cutoff. Everything else keeps the crisp discard and alpha 1.0.
    bool alpha_to_coverage =
        (pc.shadingFlags & BF_SHADING_ALPHA_TO_COVERAGE) != 0u &&
        IS_ALPHA_TO_COVERAGE(mat) && IS_ALPHA_TESTED(mat) && !IS_TRANSPARENT(mat);
    if (IS_ALPHA_TESTED(mat)) {
        if (alpha_to_coverage) {
            if (alpha <= 0.0) discard;
        } else if (alpha < 0.5) {
            discard;
        }
    }

    // Geometry frame. Cooked winding makes the camera-facing side the
    // rasteriser's !gl_FrontFacing side, and its stored vertex normals already
    // point toward the viewer. Only the away-facing side of a double-sided
    // surface (gl_FrontFacing, rendered with culling disabled) needs its normal
    // mirrored so the two-sided face lights toward the camera. Foliage cards
    // carry spherical clump normals that must keep their authored direction so
    // the clump shades as a volume instead of flattening toward the viewer.
    vec3 n = normalize(inNormal);
    if (gl_FrontFacing && inFoliageCard == 0u) n = -n;
    if (HAS_NORMAL_TEX(mat)) {
        // The tangent frame is only needed to resolve a normal map; skip the
        // per-fragment normalize/cross entirely for materials without one.
        // build_tbn against the already-mirrored n produces the same tangent
        // and the correctly mirrored bitangent as building it first and
        // negating bt for the back face.
        vec3 t, bt;
        build_tbn(n, inTangent, t, bt);
        // Cooked normal maps are BC5 (two channels); reconstruct z so the
        // tangent-space normal stays on the unit hemisphere instead of
        // collapsing to (x, y, -1).
        vec2 map_xy = sample_material_texture_ab(
            mat.normalTexture, uv, vec4(0.5, 0.5, 0.0, 1.0)).xy * 2.0 - 1.0;
        vec3 map_n = vec3(map_xy, sqrt(max(1.0 - dot(map_xy, map_xy), 1e-4)));
        n = normalize(t * map_n.x + bt * map_n.y + n * map_n.z);
    }

    // ORM: R = occlusion, G = roughness, B = metallic (glTF metallic-roughness
    // packs G/B; R is the packed occlusion channel). Separate roughness and
    // metallic maps follow the same G/B channel convention.
    float metallic  = mat.metalness;
    float roughness = mat.roughness;
    float ao        = 1.0;
    if (HAS_METALLIC_ROUGHNESS_TEX(mat)) {
        vec3 orm = sample_material_texture_ab(
            mat.metallicRoughnessTexture, uv, vec4(1.0, 1.0, 0.0, 1.0)).rgb;
        ao        = mix(1.0, orm.r, mat.aoStrength);
        roughness *= orm.g;
        metallic  *= orm.b;
    } else {
        if (HAS_ROUGHNESS_TEX(mat)) {
            roughness *= sample_material_texture_ab(
                mat.roughnessTexture, uv, vec4(1.0)).g;
        }
        if (HAS_METALNESS_TEX(mat)) {
            metallic *= sample_material_texture_ab(
                mat.metalnessTexture, uv, vec4(1.0)).b;
        }
    }
    if (HAS_AO_TEX(mat)) {
        ao = mix(1.0, sample_material_texture_ab(
            mat.ambientOcclusionTexture, uv, vec4(1.0)).r, mat.aoStrength);
    }
    roughness = clamp(roughness, 0.045, 1.0);
    metallic  = clamp(metallic, 0.0, 1.0);

    vec3 emissive = mat.emissiveColor * mat.emissiveIntensity;
    if (mat.emissiveIntensity > 0.0 && HAS_EMISSIVE_TEX(mat)) {
        emissive *= sample_material_texture_ab(
            mat.emissiveTexture, uv, vec4(0.0)).rgb;
    }

    Geometry_Surface surface;
    surface.base_colour       = albedo.rgb;
    surface.normal            = n;
    surface.emissive          = emissive;
    surface.subsurface        = mat.subsurfaceColor;
    surface.metallic          = metallic;
    surface.roughness         = roughness;
    surface.ao                = ao;
    surface.opacity           = alpha;
    surface.transparent       = IS_TRANSPARENT(mat);
    surface.alpha_to_coverage = alpha_to_coverage;
    surface.has_normal_map    = HAS_NORMAL_TEX(mat);
    surface.interior_shadow   = inFoliageInterior;
    surface.lod               = UNPACK_VISIBILITY_LOD(payload);
    outColor = bf_shade_geometry(inWorldPos, surface);
}
