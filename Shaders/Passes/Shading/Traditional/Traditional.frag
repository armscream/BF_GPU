#version 460
#extension GL_GOOGLE_include_directive : require

#include "../../../Includes/Core.glsl"
#include "../../../Includes/Common/Visibility.glsl"
#include "../../../Includes/Common/FrameGlobalContext.glsl"
#include "../../../Includes/Common/Camera.glsl"
#include "../../../Includes/Common/Material.glsl"
#include "../../../Includes/Common/Light.glsl"
#include "../../../Includes/Common/ShadowCascade.glsl"
#include "../../../Includes/Utils/Color.glsl"
#include "../../../Includes/Utils/LodFade.glsl"
#include "../../../Includes/PushConstants/TraditionalMeshletPassPC.glsl"

layout(push_constant) uniform PushConstants {
   TraditionalMeshletPassPC pc;
};

// Fixed scene resources, bound as static combined samplers in the per-pass set.
// Sampling through the bindless runtime arrays costs an order of magnitude more
// per fragment on the reference iGPU, and this pass is the biggest consumer
// (up to 18 shadow taps plus two environment lookups per pixel).
layout(set = 2, binding = 1) uniform sampler2DArray bfShadowMap;
layout(set = 2, binding = 2) uniform samplerCube bfEnvironment;
layout(set = 2, binding = 3) uniform samplerCube bfIrradiance;
layout(set = 2, binding = 4) uniform sampler2D bfBrdfLut;

layout(location = 0) in vec3 inNormal;
layout(location = 1) in vec4 inTangent;
layout(location = 2) in vec2 inUV;
layout(location = 3) in flat uvec3 inId;
layout(location = 4) in vec3 inWorldPos;
layout(location = 5) in flat uint inLodFade;
layout(location = 6) in float inHidden;

layout(location = 0) out vec4 outColor;

// NOTE: PI is provided by Core.glsl; do not redeclare it.
// Shadow map resolution; must match SHADOW_MAP_SIZE in Vk_Shadow.odin.
const int SHADOW_MAP_SIZE = 2048;

// Traditional shading flags; must match TR_SHADING_* in Gpu_Types.odin.
const uint BF_SHADING_SPECULAR_AA = 1u;
const uint BF_SHADING_BINDLESS_BYPASS = 2u;
const uint BF_SHADING_ALPHA_TO_COVERAGE = 4u;

// ---------------------------------------------------------------------------
// BRDF
// ---------------------------------------------------------------------------

float D_GGX(float NoH, float alpha) {
    float a2 = alpha * alpha;
    float d  = NoH * NoH * (a2 - 1.0) + 1.0;
    return a2 / max(PI * d * d, 1e-7);
}

float V_SmithGGXCorrelated(float NoV, float NoL, float alpha) {
    float a2 = alpha * alpha;
    float lambdaV = NoL * sqrt(NoV * NoV * (1.0 - a2) + a2);
    float lambdaL = NoV * sqrt(NoL * NoL * (1.0 - a2) + a2);
    return 0.5 / max(lambdaV + lambdaL, 1e-5);
}

vec3 F_Schlick(vec3 f0, float VoH) {
    float x = 1.0 - VoH;
    float x2 = x * x;
    return f0 + (vec3(1.0) - f0) * (x2 * x2 * x);
}

// Luminance above which the accumulated direct term is treated as saturated:
// once it dwarfs the displayable range, further lights cannot move the
// tonemapped result, so the per-pixel light loop can stop early. This bounds
// the cost of dense clusters (Bistro's street lights) without visible error.
#define DIRECT_SATURATION_LUMINANCE 24.0

float direct_luminance(vec3 c) {
    return dot(c, vec3(0.2126, 0.7152, 0.0722));
}

// One direct-light contribution shared by the directional, point and spot
// loops. `radiance` already carries colour, intensity and attenuation.
vec3 eval_direct_light(
    vec3 N, vec3 V, float NoV, vec3 L, vec3 radiance,
    vec3 diffuse_color, vec3 F0, float metallic, float alphaR, float shadow
) {
    float NoL = max(dot(N, L), 0.0);
    if (NoL <= 0.0 || dot(radiance, radiance) <= 0.0) return vec3(0.0);

    vec3 H = normalize(V + L);
    float NoH = max(dot(N, H), 0.0);
    float VoH = max(dot(V, H), 0.0);

    vec3 F = F_Schlick(F0, VoH);
    vec3 spec = D_GGX(NoH, alphaR) * V_SmithGGXCorrelated(NoV, NoL, alphaR) * F;
    vec3 kd = (vec3(1.0) - F) * (1.0 - metallic);
    return (kd * diffuse_color / PI + spec) * radiance * NoL * shadow;
}

// Split-sum environment BRDF lookup, generated once into the DFG LUT.
vec2 env_brdf_lut(float NoV, float roughness) {
    return texture(bfBrdfLut, vec2(clamp(NoV, 0.001, 1.0), clamp(roughness, 0.0, 1.0))).rg;
}

// PCSS: blocker search -> penumbra estimate -> variable-radius PCF.
// The sun is treated as an angular source, so the penumbra is
//   (receiver - blocker) * depthScale * tan(angular_radius) * softness
// expressed in world units and converted to shadow-map UV by the cascade
// extent. The paper's finite-light L/z form is the alternative used later for
// point/spot shadows.
// Precomputed Vogel disk (unit radius), 16-point spiral. The old code recomputed
// sqrt + cos + sin for the disk point AND cos + sin for the rotation on every
// tap of every fragment (~18 taps -> ~54 transcendentals/pixel), which dwarfed
// the 18 shadow fetches. Now: bake the disk, compute the rotation once, and each
// tap is a single rotate-multiply. Sample i of n is spread over the 16 points so
// every tap count still covers the disk.
const vec2 PCSS_VOGEL16[16] = vec2[16](
    vec2( 0.176777,  0.000000),
    vec2(-0.225772,  0.206826),
    vec2( 0.034558, -0.393771),
    vec2( 0.284571,  0.371173),
    vec2(-0.522223, -0.092374),
    vec2( 0.494695, -0.314685),
    vec2(-0.165466,  0.615525),
    vec2(-0.315561, -0.607594),
    vec2( 0.684642,  0.250030),
    vec2(-0.712256,  0.294009),
    vec2( 0.343354, -0.733729),
    vec2( 0.253730,  0.808932),
    vec2(-0.764746, -0.443186),
    vec2( 0.897134, -0.197232),
    vec2(-0.547507,  0.778772),
    vec2(-0.126487, -0.976090)
);

// Disk sample i of n, rotated by (c, s) = (cos, sin)(angle). No trig here.
vec2 pcss_disk(int i, int n, float c, float s) {
    int idx = min((i * 16) / max(n, 1), 15);
    vec2 p = PCSS_VOGEL16[idx];
    return vec2(c * p.x - s * p.y, s * p.x + c * p.y);
}

float pcss_noise(vec2 p) {
    return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
}

int pcss_taps(uint quality) {
    if (quality >= 9u) return 16;
    if (quality >= 4u) return 12;
    return 8;
}

int pcss_select_cascade(ShadowCascadeBuffer scb, float viewDepth, float noise) {
    int count = int(scb.data.params.x + 0.5);
    for (int i = 0; i < 4; ++i) {
        if (i >= count) break;
        float split = scb.data.splitDistance[i];
        if (viewDepth <= split) {
            int cascade = i;
            float band = scb.data.params.z;
            if (band > 0.0 && i + 1 < count) {
                float edge = split * (1.0 - band);
                if (viewDepth > edge) {
                    float t = smoothstep(edge, split, viewDepth);
                    if (t > noise) cascade = i + 1;
                }
            }
            return cascade;
        }
    }
    return -1;
}

float sample_directional_shadow(vec3 worldPos, vec3 n, float NoL, float viewDepth) {
    if (pc.shadowPcfTaps == 0u) return 1.0;
    if (pc.shadowEnabled == 0u) return 1.0;
    // Surface faces away from the light: eval_direct_light zeroes the term, so
    // the PCSS taps would be pure waste.
    if (NoL <= 0.0) return 1.0;

    // Read fields through the buffer reference rather than copying the whole
    // ShadowCascadeData (mat4[4] + 7 vec4) into registers per fragment.
    ShadowCascadeBuffer scb = pc.shadowCascadeBufferAddr;
    float noise = pcss_noise(gl_FragCoord.xy);
    int cascade = pcss_select_cascade(scb, viewDepth, noise);
    if (cascade < 0) return 1.0;

    float texelWorld = scb.data.texelWorld[cascade];
    float extent = max(scb.data.extent[cascade], 1e-4);
    float depthNear = scb.data.depthNear[cascade];
    float depthFar = scb.data.depthFar[cascade];
    float depthScale = max(depthFar - depthNear, 1e-4);
    float sunTan = max(scb.data.params.y, 1e-6);

    vec4 lp = scb.data.viewProj[cascade] * vec4(worldPos + n * (2.0 * texelWorld), 1.0);
    if (abs(lp.w) < 1e-6) return 1.0;
    vec3 p = lp.xyz / lp.w;
    if (p.z < 0.0 || p.z > 1.0) return 1.0;
    vec2 uv = p.xy * 0.5 + 0.5;
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) return 1.0;

    float bias = 0.0008 + 0.0030 * (1.0 - NoL);
    float receiver = p.z - bias;
    // The blocker search spans the maximum penumbra radius by design (the
    // per-fragment estimate below narrows the PCF radius). The old
    // depthScale*sunTan/extent expression always clamped here anyway.
    float maxRadiusUV = max(scb.data.params.w, 1.0 / float(SHADOW_MAP_SIZE));
    float searchUV = maxRadiusUV;
    float angle = noise * 6.28318530718;
    // Rotation trig computed once per fragment instead of once per tap.
    float rc = cos(angle);
    float rs = sin(angle);
    int taps = pcss_taps(pc.shadowPcfTaps);
    // The blocker pass is only an average, so half the taps suffice and roughly
    // halve the per-fragment shadow fetches.
    int blockerTaps = max(taps / 2, 4);

    // 1. Blocker search. Average the shadow-map depths of the samples closer
    // than the receiver. No blockers means fully lit.
    float blockerSum = 0.0;
    float blockerCount = 0.0;
    for (int i = 0; i < 32; ++i) {
        if (i >= blockerTaps) break;
        vec2 offset = pcss_disk(i, blockerTaps, rc, rs) * searchUV;
        vec2 suv = clamp(uv + offset, 0.0, 1.0);
        float depth = textureLod(bfShadowMap, vec3(suv, float(cascade)), 0.0).r;
        if (depth < receiver) {
            blockerSum += depth;
            blockerCount += 1.0;
        }
    }
    if (blockerCount < 1.0) return 1.0;

    // 2. Penumbra size from the receiver-blocker separation. depthScale turns
    // the NDC depth difference back into light-space world units.
    float avgBlocker = blockerSum / blockerCount;
    float penumbraWorld = max(receiver - avgBlocker, 0.0) * depthScale * sunTan;
    float radiusUV = clamp(penumbraWorld / extent,
                           1.0 / float(SHADOW_MAP_SIZE), maxRadiusUV);

    // 3. Variable-radius PCF.
    float visible = 0.0;
    for (int i = 0; i < 32; ++i) {
        if (i >= taps) break;
        vec2 offset = pcss_disk(i, taps, rc, rs) * radiusUV;
        vec2 suv = clamp(uv + offset, 0.0, 1.0);
        float depth = textureLod(bfShadowMap, vec3(suv, float(cascade)), 0.0).r;
        visible += (receiver <= depth) ? 1.0 : 0.0;
    }
    return visible / float(taps);
}

vec3 aces_tonemap(vec3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

void build_tbn(vec3 n, vec4 tangent, out vec3 t, out vec3 b) {
    t = tangent.xyz;
    if (dot(t, t) < 1e-8) {
        t = abs(n.z) < 0.999 ? cross(vec3(0.0, 0.0, 1.0), n) : cross(vec3(1.0, 0.0, 0.0), n);
    }
    t = normalize(t - n * dot(n, t));
    b = cross(n, t) * (tangent.w < 0.0 ? -1.0 : 1.0);
}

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
                float ts = float(max(st.tileSize, 1u));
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
    // Dithered LOD transition: the depth prepass applies the identical test, so
    // the level that won a pixel's depth is also the one shaded here.
    if (bf_lod_fade_discard(inLodFade, gl_FragCoord.xy)) discard;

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
    FrameContextBuffer ctxRef = pc.frameGlobalContextBufferAddr;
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
        IS_ALPHA_TO_COVERAGE(mat) && !IS_TRANSPARENT(mat);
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
    // mirrored so the two-sided face lights toward the camera.
    vec3 n = normalize(inNormal);
    if (gl_FrontFacing) n = -n;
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

    // View direction from the active camera, plus the view-space depth the
    // cluster lookup needs. Fetched once so the light loop and the cluster
    // resolve share the same camera.
    vec3 V = vec3(0.0, 0.0, 1.0);
    uint camDense = GET_SPARSE_INDEX(ctxRef.data.cameraSparseMapBufferAddr, ctxRef.data.activeCameraEntity);
    bool hasCamera = camDense != INVALID_INDEX;
    float viewDepth = 0.0;
    // Cluster depth bounds are decoupled from the camera planes; the host caps
    // clusterFar to the point/spot light reach. Fall back to the camera planes
    // only when the host did not publish them.
    float clusterNear = ctxRef.data.clusterNear;
    float clusterFar  = ctxRef.data.clusterFar;
    if (hasCamera) {
        // Read only the fields the pass uses; materialising the whole 432-byte
        // CameraComponent per fragment (six matrices + frustum planes) for
        // eye/view is pure waste.
        vec4 eye = (ctxRef.data.cameraBufferAddr).data[camDense].eye;
        mat4 view = (ctxRef.data.cameraBufferAddr).data[camDense].view;
        V = normalize(eye.xyz - inWorldPos);
        viewDepth = -(view * vec4(inWorldPos, 1.0)).z;
        if (clusterNear <= 0.0 || clusterFar <= clusterNear) {
            vec4 cparams = (ctxRef.data.cameraBufferAddr).data[camDense].params;
            clusterNear = cparams.x;
            clusterFar  = cparams.y;
        }
    }
    float NoV = max(dot(n, V), 1e-4);

    // ORM: R = occlusion, G = roughness, B = metallic (glTF metallic-roughness
    // packs G/B; R is the packed occlusion channel).
    float metallic  = mat.metalness;
    float roughness = mat.roughness;
    float ao        = 1.0;
    if (HAS_METALLIC_ROUGHNESS_TEX(mat)) {
        vec3 orm = sample_material_texture_ab(
            mat.metallicRoughnessTexture, uv, vec4(1.0, 1.0, 0.0, 1.0)).rgb;
        ao        = mix(1.0, orm.r, mat.aoStrength);
        roughness *= orm.g;
        metallic  *= orm.b;
    } else if (HAS_AO_TEX(mat)) {
        ao = mix(1.0, sample_material_texture_ab(
            mat.ambientOcclusionTexture, uv, vec4(1.0)).r, mat.aoStrength);
    }
    roughness = clamp(roughness, 0.045, 1.0);
    metallic  = clamp(metallic, 0.0, 1.0);

    // Specular anti-aliasing: widen roughness by the screen-space normal
    // variance so high-frequency normal maps cannot produce sub-pixel
    // specular sparkle. The variance is clamped so flat surfaces keep their
    // authored roughness and mirror-like reflections stay sharp. Only a normal
    // map injects enough high-frequency detail to sparkle; a plain interpolated
    // vertex normal has negligible variance, so skip the derivatives there.
    if ((pc.shadingFlags & BF_SHADING_SPECULAR_AA) != 0u && HAS_NORMAL_TEX(mat)) {
        vec3 dndx = dFdx(n);
        vec3 dndy = dFdy(n);
        float normalVariance = 0.25 * (dot(dndx, dndx) + dot(dndy, dndy));
        float kernelRoughness = min(2.0 * normalVariance, 0.18);
        roughness = min(sqrt(roughness * roughness + kernelRoughness), 1.0);
    }
    float alphaR = roughness * roughness;

#ifdef BF_SHADING_DEBUG_VIEWS
    // Debug visualization (DEBUG builds only; the host pushes 0 in RELEASE, so
    // the release shader is compiled without this block to drop its registers).
    // Geometry views replace the shaded radiance with the raw channel so the
    // composite can pass it through without exposure or tonemapping.
    if (pc.debugView != 0u) {
        vec3 dbg = albedo.rgb;
        if (pc.debugView == 1u) {          // Wireframe: the line pipeline
            dbg = vec3(1.0);               // draws white edges.
        } else if (pc.debugView == 2u) {   // Normals (view-independent)
            dbg = n * 0.5 + 0.5;
        } else if (pc.debugView == 3u) {   // Albedo
            dbg = albedo.rgb;
        } else if (pc.debugView == 17u) {  // Unlit: albedo, no lighting
            dbg = albedo.rgb;
        } else if (pc.debugView == 4u) {   // Metallic
            dbg = vec3(metallic);
        } else if (pc.debugView == 5u) {   // Roughness
            dbg = vec3(roughness);
        } else if (pc.debugView == 12u) {  // LOD tint
            uint lod = UNPACK_VISIBILITY_LOD(payload);
            const vec3 lodColors[4] = vec3[4](
                vec3(0.20, 0.60, 1.00), vec3(0.30, 1.00, 0.40),
                vec3(1.00, 0.80, 0.20), vec3(1.00, 0.30, 0.30));
            dbg = lodColors[min(lod, 3u)];
        }
        outColor = vec4(dbg, 1.0);
        return;
    }
#endif

    vec3 F0 = mix(vec3(0.04), albedo.rgb, metallic);
    vec3 diffuse_color = albedo.rgb * (1.0 - metallic);

    // Key light. Authored directional lights drive the direct term; the
    // environment sun is the fallback when the scene has none. Both use the
    // same surface-to-light convention.
    vec3 envSun = vec3(ctxRef.data.sunDirX, ctxRef.data.sunDirY, ctxRef.data.sunDirZ);
    bool hasDirectionalLights =
        ctxRef.data.directionLightCount > 0u && BF_BUFFER_PRESENT(ctxRef.data.directionLightDataBufferAddr);

    vec3 keyL = dot(envSun, envSun) > 0.25 ? normalize(envSun) : normalize(vec3(0.60, 0.55, -0.45));
    vec3 keyRadiance = vec3(ctxRef.data.sunRadianceX, ctxRef.data.sunRadianceY, ctxRef.data.sunRadianceZ);
    if (dot(keyRadiance, keyRadiance) < 1e-4) keyRadiance = vec3(1.15, 1.12, 1.06);
    if (hasDirectionalLights) {
        GpuDirectionalLight first = GET_DIRECTIONAL_LIGHT(ctxRef.data.directionLightDataBufferAddr, 0u);
        keyL = normalize(first.directionIntensity.xyz);
        keyRadiance = first.colour.rgb * first.directionIntensity.w;
    }
    float keyNoL = max(dot(n, keyL), 0.0);

    vec3 direct = vec3(0.0);
    if (hasDirectionalLights) {
        for (uint i = 0u; i < ctxRef.data.directionLightCount; ++i) {
            GpuDirectionalLight light = GET_DIRECTIONAL_LIGHT(ctxRef.data.directionLightDataBufferAddr, i);
            vec3 L = normalize(light.directionIntensity.xyz);
            float NoL = max(dot(n, L), 0.0);
            float shadow = (light.flags.y != 0u)
                ? sample_directional_shadow(inWorldPos, n, NoL, viewDepth)
                : 1.0;
            direct += eval_direct_light(
                n, V, NoV, L, light.colour.rgb * light.directionIntensity.w,
                diffuse_color, F0, metallic, alphaR, shadow);
            if (direct_luminance(direct) > DIRECT_SATURATION_LUMINANCE) break;
        }
    } else {
        float shadow_sun = sample_directional_shadow(inWorldPos, n, keyNoL, viewDepth);
        direct += eval_direct_light(
            n, V, NoV, keyL, keyRadiance,
            diffuse_color, F0, metallic, alphaR, shadow_sun);
    }

    // Clustered Forward+ point / spot lights. The cluster culling pass wrote
    // one range per (16x16 tile, exponential depth slice); the lookup matches
    // the tile grid origin and slice partition the compute pass used.
    if ((ctxRef.data.enableForwardPlusPointLights != 0u || ctxRef.data.enableForwardPlusSpotLights != 0u) &&
        hasCamera && BF_BUFFER_PRESENT(ctxRef.data.forwardPlusClusterRangeBufferAddr)) {
        uint clusterIndex = ForwardPlusClusterIndex(
            ctxRef.data.tileSize, ctxRef.data.tileCountX, ctxRef.data.tileCountY, ctxRef.data.clusterSliceCount,
            gl_FragCoord.xy, viewDepth, clusterNear, clusterFar);
        ForwardPlusClusterRange cluster =
            GET_CLUSTER_RANGE(ctxRef.data.forwardPlusClusterRangeBufferAddr, clusterIndex);

        if (ctxRef.data.enableForwardPlusPointLights != 0u) {
            for (uint i = 0u; i < cluster.pointCount; ++i) {
                uint lightIndex = GET_CLUSTER_POINT_INDEX(
                    ctxRef.data.forwardPlusClusterPointIndexListBufferAddr, cluster.pointOffset + i);
                GpuPointLight light = GET_POINT_LIGHT(ctxRef.data.pointLightDataBufferAddr, lightIndex);

                vec3 toLight = light.positionRadius.xyz - inWorldPos;
                float dist = length(toLight);
                float range = light.positionRadius.w;
                if (dist >= range || dist <= 1e-4) continue;

                float d = dist / range;
                float d2 = d * d;
                float window = clamp(1.0 - d2 * d2, 0.0, 1.0);
                float atten = (window * window) / max(dist * dist, 1e-4);
                vec3 radiance = light.colourIntensity.rgb * light.colourIntensity.w * atten;
                direct += eval_direct_light(
                    n, V, NoV, toLight / dist, radiance,
                    diffuse_color, F0, metallic, alphaR, 1.0);
                if (direct_luminance(direct) > DIRECT_SATURATION_LUMINANCE) break;
            }
        }

        if (ctxRef.data.enableForwardPlusSpotLights != 0u) {
            for (uint i = 0u; i < cluster.spotCount; ++i) {
                uint lightIndex = GET_CLUSTER_SPOT_INDEX(
                    ctxRef.data.forwardPlusClusterSpotIndexListBufferAddr, cluster.spotOffset + i);
                GpuSpotLight light = GET_SPOT_LIGHT(ctxRef.data.spotLightDataBufferAddr, lightIndex);

                vec3 toLight = light.positionRadius.xyz - inWorldPos;
                float dist = length(toLight);
                float range = light.positionRadius.w;
                if (dist >= range || dist <= 1e-4) continue;

                vec3 L = toLight / dist;
                vec3 spotDir = normalize(light.directionCosOuter.xyz);
                float cosTheta = dot(-L, spotDir);
                float cosOuter = light.directionCosOuter.w;
                float cosInner = light.coneParams.x;
                float cone = clamp((cosTheta - cosOuter) / max(cosInner - cosOuter, 1e-4), 0.0, 1.0);
                if (cone <= 0.0) continue;

                float d = dist / range;
                float d2 = d * d;
                float window = clamp(1.0 - d2 * d2, 0.0, 1.0);
                float atten = (window * window) / max(dist * dist, 1e-4);
                vec3 radiance = light.colourIntensity.rgb * light.colourIntensity.w * atten * cone;
                direct += eval_direct_light(
                    n, V, NoV, L, radiance,
                    diffuse_color, F0, metallic, alphaR, 1.0);
                if (direct_luminance(direct) > DIRECT_SATURATION_LUMINANCE) break;
            }
        }
    }

    // Ambient diffuse: dedicated cosine-convolved irradiance cube, so the
    // directional sky (bright zenith, darker ground) survives instead of
    // collapsing to the prefiltered chain's single top-mip average.
    // NOTE: a previous "enclosure AO" term sampled the shadow map 12 texels
    // along the normal and multiplied into sky_visibility. On curved geometry
    // that offset lands behind other parts, drove sky_visibility to ~0.1 and
    // crushed all IBL (the helmet looked black). It is removed; the directional
    // PCF shadow still occludes the direct sun at full quality.
	    uint envIdx = ctxRef.data.activeEnvironmentIndex;
	    float envMaxLod = 8.0; // ENV_CUBE_MIP_COUNT - 1 (256² cube, 9 levels)
	    float ambient_scale = max(ctxRef.data.ambientStrength, 0.0);
	    // Procedural sky mode supplies its own resolved sky ambient so a night HDRI
	    // cube does not leave daytime geometry black.
	    bool proceduralSky = (ctxRef.data.skyFlags & 2u) != 0u;
	    vec3 skyAmbient = vec3(ctxRef.data.skyAmbientR, ctxRef.data.skyAmbientG, ctxRef.data.skyAmbientB);
    // A pure metal has no diffuse lobe, so skip the irradiance cube sample
    // entirely. `diffuse_color` is albedo * (1 - metallic).
    vec3 ambient = vec3(0.0);
    if (max(diffuse_color.r, max(diffuse_color.g, diffuse_color.b)) > 1e-4) {
        vec3 irradiance = (envIdx == INVALID_INDEX)
            ? bf_env_cube(bfEnvironment, envIdx, n, envMaxLod)
            : texture(bfIrradiance, n).rgb;
		if (proceduralSky) {
			ambient = diffuse_color * skyAmbient * ao;
		} else {
			ambient = diffuse_color * irradiance * ao * ambient_scale;
		}
    }

    // Specular IBL: prefiltered environment along the reflection vector,
    // scaled by the split-sum BRDF. Roughness picks the mip level, so a
    // rough metal blurs toward the average while a smooth one mirrors
    // the sky.
    vec3 R = reflect(-V, n);
    vec3 prefiltered = bf_env_cube(bfEnvironment, envIdx, R, roughness * envMaxLod);
    vec2 ab = env_brdf_lut(NoV, roughness);
    // Horizon-aware specular occlusion: a high-roughness reflection is covered
    // by the same surface occlusion that attenuates diffuse IBL.
    float spec_ao = clamp(pow(NoV + ao, exp2(-16.0 * roughness - 1.0)) - 1.0 + ao, 0.0, 1.0);
	if (proceduralSky) {
		prefiltered = skyAmbient;
		ambient_scale = 1.0;
	}
    vec3 specular_env = prefiltered * (F0 * ab.x + ab.y) * spec_ao * ambient_scale;

    vec3 emissive = mat.emissiveColor * mat.emissiveIntensity;
    if (mat.emissiveIntensity > 0.0 && HAS_EMISSIVE_TEX(mat)) {
        emissive *= sample_material_texture_ab(
            mat.emissiveTexture, uv, vec4(0.0)).rgb;
    }

    // Scene-referred output: exposure and ACES live in the composite pass so
    // the bloom chain operates on linear radiance.
    vec3 color = direct + ambient + specular_env + emissive;

    // Premultiplied alpha: the reflection term is already an opaque
    // contribution, while the lit albedo is attenuated by the source alpha.
    if (IS_TRANSPARENT(mat)) {
        vec3 premul = (direct + ambient + emissive) * alpha + specular_env;
        outColor = vec4(premul, alpha);
    } else {
        // Only opted-in materials emit <1 alpha; every other opaque fragment
        // writes 1.0 so the pipeline's alpha-to-coverage is a no-op for it.
        float coverage = alpha_to_coverage ? alpha : 1.0;
        outColor = vec4(color, coverage);
    }
}
