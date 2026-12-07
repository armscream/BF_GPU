#ifndef BF_GPU_INCLUDES_CMAA2_GLSL
#define BF_GPU_INCLUDES_CMAA2_GLSL

// CMAA2 (Conservative Morphological Anti-Aliasing, version 2.3).
//
// Port of the reference implementation by Filip Strugar / Intel
// (GameTechDev/CMAA2, Apache-2.0). Three passes:
//
//   1. CMAA2Edges.comp   edge detection + candidate append (one thread per 2x2)
//   2. CMAA2Shapes.comp  Z-shape processing, one thread per candidate
//   3. CMAA2Resolve.frag local simple shapes + deferred Z proposals -> swapchain
//
// Optimisations over the first prototype (and matching the reference's intent):
//   * One uint of edge data per 2x2 pixel block (four 4-bit nibbles), written by
//     a single thread, instead of one uint per pixel. 4x less edge bandwidth.
//   * The edge pass appends corner candidates to a GPU list; the Z pass is a 1D
//     dispatch over that list rather than over every pixel.
//   * Local-contrast adaptation reads the perpendicular edge aggregate, exactly
//     like the reference, which is what makes the detector conservative in
//     textured regions.
//
// Edge nibble layout (matches PackEdges / UnpackEdges):
//   bit 0 (R) edge to the right
//   bit 1 (G) edge to the bottom
//   bit 2 (B) edge to the left
//   bit 3 (A) edge to the top
//
// Deviations from HLSL: `mad()` is spelled `a * b + c`; `saturate()` is
// `clamp(..., 0, 1)`. The LDR source is an sRGB image, so texelFetch() already
// returns linear light and RGBToLumaForEdges() applies sqrt().

#define CMAA2_MAX_LINE_LENGTH        86u

#define CMAA2_SYMMETRY_CORRECTION    0.22
#define CMAA2_SIMPLE_WEIGHT          0.8
#define CMAA2_COMPLEX_WEIGHT         1.8

#define CMAA2_CONTROL_CANDIDATES     0u
#define CMAA2_CONTROL_ITEMS          1u

// Push constants. Mirrors PC_CMAA2 in Vk_Cmaa2.odin (44 bytes, std430).
struct Cmaa2PC {
    uint  width;
    uint  height;
    float edgeThreshold;
    float localContrast;
    float bluriness;
    uint  itemCapacity;
    uint  maxLineLength;
    uint  candidateCapacity;
    uint  extraSharpness; // 0 = normal preset, 1 = extra sharpness
    uint  geometryEdges;  // 0 = colour-only edges, 1 = add depth-discontinuity edges
    float geometryThreshold; // relative depth jump that counts as a silhouette
};

layout(push_constant) uniform Cmaa2PushConstants {
    Cmaa2PC pc;
};

layout(set = 0, binding = 0) uniform sampler2D cmaa2_source;
layout(set = 0, binding = 1) buffer Cmaa2EdgeBuffer      { uint  cmaa2_edges[];      };
layout(set = 0, binding = 2) buffer Cmaa2HeadBuffer      { uint  cmaa2_heads[];      };
layout(set = 0, binding = 3) buffer Cmaa2ControlBuffer   { uint  cmaa2_control[];    };
layout(set = 0, binding = 4) buffer Cmaa2ItemBuffer      { uvec2 cmaa2_items[];      };
layout(set = 0, binding = 5) buffer Cmaa2CandidateBuffer { uint  cmaa2_candidates[]; };
// Scene depth for optional silhouette edges. Bound as a 2D sampler; only read
// when pc.geometryEdges is set. When the setting is off the producer still
// binds a valid image (the LDR target) so descriptor validation stays happy.
layout(set = 0, binding = 6) uniform sampler2D cmaa2_depth;

// ---------------------------------------------------------------------------
// Address helpers.

ivec2 cmaa2_size() {
    return ivec2(int(pc.width), int(pc.height));
}

ivec2 cmaa2_clamp(ivec2 p) {
    return clamp(p, ivec2(0, 0), cmaa2_size() - ivec2(1, 1));
}

// One edge word per 2x2 block; also the deferred-list head index.
uint cmaa2_block_index(ivec2 p) {
    p = cmaa2_clamp(p);
    uint bw = (pc.width + 1u) / 2u;
    return uint(p.y >> 1) * bw + uint(p.x >> 1);
}

vec3 cmaa2_load_source(ivec2 p) {
    return texelFetch(cmaa2_source, cmaa2_clamp(p), 0).rgb;
}

float cmaa2_luma(vec3 linearRGB) {
    return dot(sqrt(max(linearRGB, vec3(0.0))), vec3(0.299, 0.587, 0.114));
}

float cmaa2_load_depth(ivec2 p) {
    return texelFetch(cmaa2_depth, cmaa2_clamp(p), 0).r;
}

// A silhouette exists when neighbouring depths differ by more than a relative
// fraction of the nearer one. The absolute floor is derived from the same
// threshold (0.025*rel, i.e. 0.0005 at the default rel=0.02) so one slider
// tunes both. The test is symmetric so the left edge of a pixel and the right
// edge of its neighbour agree, which the shape tracing relies on.
bool cmaa2_depth_edge(float a, float b) {
    float lo = min(a, b);
    float hi = max(a, b);
    float rel = max(pc.geometryThreshold, 1.0e-5);
    return (hi - lo) > (rel * lo + rel * 0.025);
}

uint cmaa2_load_edge(ivec2 p) {
    // Out-of-bounds reads behave like the reference's typed Load (zero).
    if (p.x < 0 || p.y < 0 || p.x >= int(pc.width) || p.y >= int(pc.height)) {
        return 0u;
    }
    uint word = cmaa2_edges[cmaa2_block_index(p)];
    uint shift = uint(((p.y & 1) << 1) | (p.x & 1)) * 4u;
    return (word >> shift) & 0xFu;
}

vec4 cmaa2_unpack_edges(uint value) {
    return vec4(float(value & 0x01u), float((value >> 1) & 0x01u),
                float((value >> 2) & 0x01u), float((value >> 3) & 0x01u));
}

bool cmaa2_is_candidate(vec4 edges) {
    // At least one two-edge corner (the reference's candidate predicate).
    return (edges.x * edges.y + edges.y * edges.z + edges.z * edges.w + edges.w * edges.x) != 0.0;
}

void cmaa2_append_candidate(uint edgeNibble, uint x, uint y) {
    if (!cmaa2_is_candidate(cmaa2_unpack_edges(edgeNibble))) {
        return;
    }
    uint index = atomicAdd(cmaa2_control[CMAA2_CONTROL_CANDIDATES], 1u);
    if (index < pc.candidateCapacity) {
        cmaa2_candidates[index] = x | (y << 16);
    }
}

// ---------------------------------------------------------------------------
// Internal colour packing (R11G11B10_E4, as in the reference). LDR only.

uint cmaa2_f16_bits(float v) {
    return packHalf2x16(vec2(v, 0.0));
}

uint cmaa2_pack_color(vec3 rgb) {
    rgb = clamp(rgb, vec3(0.0), vec3(1.999999));
    uint r = ((cmaa2_f16_bits(rgb.r) + 4u) >> 3) & 0x000007FFu;
    uint g = ((cmaa2_f16_bits(rgb.g) + 4u) << 8) & 0x003FF800u;
    uint b = ((cmaa2_f16_bits(rgb.b) + 8u) << 18) & 0xFFC00000u;
    return r | g | b;
}

vec3 cmaa2_unpack_color(uint v) {
    float r = unpackHalf2x16((v << 3) & 0x00003FF8u).x;
    float g = unpackHalf2x16((v >> 8) & 0x00003FF8u).x;
    float b = unpackHalf2x16((v >> 18) & 0x00003FF0u).x;
    return vec3(r, g, b);
}

// ---------------------------------------------------------------------------
// Deferred proposal list. A proposal is keyed by the 2x2 block it lands in and
// stored in a per-block singly-linked list, exactly like the reference.

void cmaa2_store_color_sample(ivec2 pixelPos, vec3 color, bool isComplexShape) {
    if (pixelPos.x < 0 || pixelPos.y < 0 ||
        pixelPos.x >= int(pc.width) || pixelPos.y >= int(pc.height)) {
        return;
    }

    uint itemIndex = atomicAdd(cmaa2_control[CMAA2_CONTROL_ITEMS], 1u);
    if (itemIndex >= pc.itemCapacity) {
        return;
    }

    uint blockIdx = cmaa2_block_index(pixelPos);
    uint offsetXY = uint(((pixelPos.y & 1) << 1) | (pixelPos.x & 1));
    uint header   = (offsetXY << 30) | (isComplexShape ? (1u << 26) : 0u);

    uint oldHead = atomicExchange(cmaa2_heads[blockIdx], itemIndex | header);
    cmaa2_items[itemIndex] = uvec2(oldHead, cmaa2_pack_color(color));
}

// ---------------------------------------------------------------------------
// Simple (L-shaped) shape blending.

vec4 cmaa2_compute_simple_shape_blend_values(
    vec4 edges, vec4 edgesLeft, vec4 edgesRight, vec4 edgesTop, vec4 edgesBottom,
    bool dontTestShapeValidity)
{
    float fromRight = edges.r;
    float fromBelow = edges.g;
    float fromLeft  = edges.b;
    float fromAbove = edges.a;

    float blurCoeff = pc.bluriness;

    float numberOfEdges = dot(edges, vec4(1.0));
    float numberOfEdgesAllAround =
        dot(edgesLeft.bga + edgesRight.rga + edgesTop.rba + edgesBottom.rgb, vec3(1.0));

    if (!dontTestShapeValidity) {
        if (numberOfEdges == 1.0) {
            blurCoeff = 0.0;
        }
        if (numberOfEdges == 2.0) {
            blurCoeff *= ((1.0 - fromBelow * fromAbove) * (1.0 - fromRight * fromLeft));
        }
    }

    if (numberOfEdges == 2.0) {
        blurCoeff *= 0.75;

        float k = 0.9;
        fromRight += k * (edges.g * edgesTop.r * (1.0 - edgesLeft.g)  + edges.a * edgesBottom.r * (1.0 - edgesLeft.a));
        fromBelow += k * (edges.b * edgesRight.g * (1.0 - edgesTop.b) + edges.r * edgesLeft.g  * (1.0 - edgesTop.r));
        fromLeft  += k * (edges.a * edgesBottom.b * (1.0 - edgesRight.a) + edges.g * edgesTop.b * (1.0 - edgesRight.g));
        fromAbove += k * (edges.r * edgesLeft.a * (1.0 - edgesBottom.r) + edges.b * edgesRight.a * (1.0 - edgesBottom.b));
    }

    // Dampen more aggressively in the extra-sharpness preset.
    if (pc.extraSharpness != 0u) {
        blurCoeff *= clamp(1.15 - numberOfEdgesAllAround / 8.0, 0.0, 1.0);
    } else {
        blurCoeff *= clamp(1.30 - numberOfEdgesAllAround / 10.0, 0.0, 1.0);
    }

    return vec4(fromLeft, fromAbove, fromRight, fromBelow) * blurCoeff;
}

// ---------------------------------------------------------------------------
// Z-shape detection and blending.

void cmaa2_detect_zs_horizontal(
    vec4 edges, vec4 edgesM1P0, vec4 edgesP1P0, vec4 edgesP2P0,
    out float invertedZScore, out float normalZScore)
{
    invertedZScore = edges.r * edges.g * edgesP1P0.a;
    invertedZScore *= 2.0 + (edgesM1P0.g + edgesP2P0.a) - (edges.a + edgesP1P0.g)
                    - 0.7 * (edgesP2P0.g + edgesM1P0.a + edges.b + edgesP1P0.r);

    normalZScore = edges.r * edges.a * edgesP1P0.g;
    normalZScore *= 2.0 + (edgesM1P0.a + edgesP2P0.g) - (edges.g + edgesP1P0.a)
                  - 0.7 * (edgesP2P0.a + edgesM1P0.g + edges.b + edgesP1P0.r);
}

void cmaa2_find_z_line_lengths(
    out float lineLengthLeft, out float lineLengthRight,
    ivec2 screenPos, bool horizontal, bool invertedZShape, vec2 stepRight)
{
    uint maskLeft, bitsContinueLeft, maskRight, bitsContinueRight;
    {
        uint maskTraceLeft, maskTraceRight;
        if (horizontal) {
            maskTraceLeft  = 0x08u; // tracing top edge
            maskTraceRight = 0x02u; // tracing bottom edge
        } else {
            maskTraceLeft  = 0x04u; // tracing left edge
            maskTraceRight = 0x01u; // tracing right edge
        }
        if (invertedZShape) {
            uint tmp = maskTraceLeft;
            maskTraceLeft = maskTraceRight;
            maskTraceRight = tmp;
        }
        maskLeft = maskTraceLeft;
        bitsContinueLeft = maskTraceLeft;
        maskRight = maskTraceRight;
        bitsContinueRight = maskTraceRight;
    }

    bool continueLeft = true;
    bool continueRight = true;
    lineLengthLeft = 1.0;
    lineLengthRight = 1.0;

    for (;;) {
        // The left side walks against stepRight; tracing it with + makes both
        // ends scan the same direction and yields bogus, asymmetric line lengths.
        ivec2 pLeft  = screenPos - ivec2(stepRight * lineLengthLeft);
        ivec2 pRight = screenPos + ivec2(stepRight * (lineLengthRight + 1.0));

        uint edgeLeft  = cmaa2_load_edge(pLeft);
        uint edgeRight = cmaa2_load_edge(pRight);

        continueLeft  = continueLeft  && ((edgeLeft  & maskLeft)  == bitsContinueLeft);
        continueRight = continueRight && ((edgeRight & maskRight) == bitsContinueRight);

        lineLengthLeft  += continueLeft  ? 1.0 : 0.0;
        lineLengthRight += continueRight ? 1.0 : 0.0;

        float maxLR = max(lineLengthRight, lineLengthLeft);
        if (!continueLeft && !continueRight) {
            maxLR = float(pc.maxLineLength);
        }

        float shorter = min(lineLengthRight, lineLengthLeft);
        float limit = (pc.extraSharpness != 0u)
            ? (1.20 * shorter - 0.20)
            : (1.25 * shorter - 0.25);
        if (maxLR >= min(float(pc.maxLineLength), limit)) {
            break;
        }
    }
}

void cmaa2_blend_zs(
    ivec2 screenPos, bool horizontal, bool invertedZShape, float shapeQualityScore,
    float lineLengthLeft, float lineLengthRight, vec2 stepRight)
{
    vec2 blendDir = horizontal ? vec2(0.0, -1.0) : vec2(-1.0, 0.0);
    if (invertedZShape) {
        blendDir = -blendDir;
    }

    float leftOdd  = CMAA2_SYMMETRY_CORRECTION * float(int(lineLengthLeft)  % 2);
    float rightOdd = CMAA2_SYMMETRY_CORRECTION * float(int(lineLengthRight) % 2);

    float dampening = (pc.extraSharpness != 0u) ? 0.11 : 0.15;
    float dampenEffect = clamp((lineLengthLeft + lineLengthRight - shapeQualityScore)
                               * dampening, 0.0, 1.0);

    float loopFrom = -floor((lineLengthLeft + 1.0) / 2.0) + 1.0;
    float loopTo   =  floor((lineLengthRight + 1.0) / 2.0);

    float totalLength = (loopTo - loopFrom) + 1.0 - leftOdd - rightOdd;
    float lerpStep = 1.0 / totalLength;
    float lerpFromK = (0.5 - leftOdd - loopFrom) * lerpStep;

    for (float i = loopFrom; i <= loopTo; i += 1.0) {
        float secondPart = (i > 0.0) ? 1.0 : 0.0;
        float srcOffset = 1.0 - secondPart * 2.0;
        float lerpK = (lerpStep * i + lerpFromK) * srcOffset + secondPart;
        lerpK *= dampenEffect;

        ivec2 pixelPos = screenPos + ivec2(stepRight * i);
        vec3 colorCenter = cmaa2_load_source(pixelPos);
        vec3 colorFrom   = cmaa2_load_source(pixelPos + ivec2(blendDir * srcOffset));
        vec3 outputColor = mix(colorCenter, colorFrom, clamp(lerpK, 0.0, 1.0));

        cmaa2_store_color_sample(pixelPos, outputColor, true);
    }
}

#endif // BF_GPU_INCLUDES_CMAA2_GLSL
