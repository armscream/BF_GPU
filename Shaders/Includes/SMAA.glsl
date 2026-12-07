#ifndef BF_GPU_INCLUDES_SMAA_GLSL
#define BF_GPU_INCLUDES_SMAA_GLSL

// SMAA 1x (enhanced subpixel morphological anti-aliasing), HIGH preset.
//
// Direct port of the reference implementation (SMAA.hlsl, "Subpixel Morphological
// Antialiasing", Jimenez et al. 2011) from iryoku/smaa, MIT licensed. The area
// and search textures ship as embedded binaries (Shaders/LUTs/*.bin) and are
// sampled with a linear/clamp sampler, exactly like the reference.
//
// Two deliberate deviations from the HLSL source:
//   * `mad(a, b, c)` is spelled `a * b + c` (GLSL has no `mad`).
//   * Luma is computed after a sqrt() encode. Our LDR source is an sRGB image,
//     so texture() returns linear light; SMAA's thresholds and luma weights are
//     defined on gamma-encoded values.
//
// All helpers take the render-target texel size as an explicit parameter
// (SMAA_RT_METRICS.xy in the reference) instead of reading a function-scope
// uniform, so the same include serves all three passes.

#define SMAA_THRESHOLD 0.1
#define SMAA_MAX_SEARCH_STEPS 16
#define SMAA_MAX_SEARCH_STEPS_DIAG 8
#define SMAA_CORNER_ROUNDING 25

#define SMAA_AREATEX_MAX_DISTANCE 16.0
#define SMAA_AREATEX_MAX_DISTANCE_DIAG 20.0
#define SMAA_AREATEX_PIXEL_SIZE vec2(1.0 / 160.0, 1.0 / 560.0)
#define SMAA_AREATEX_SUBTEX_SIZE (1.0 / 7.0)
#define SMAA_SEARCHTEX_SIZE vec2(66.0, 33.0)
#define SMAA_SEARCHTEX_PACKED_SIZE vec2(64.0, 16.0)
#define SMAA_CORNER_ROUNDING_NORM (float(SMAA_CORNER_ROUNDING) / 100.0)

// Push-constant prefix shared by the three passes. Only the two texel-size
// fields are read; the block is declared truncated so the shaders do not need
// the 64-bit buffer addresses (GL_EXT_shader_explicit_arithmetic_types_int64)
// that the full PostPassPC block requires. A shader block may be smaller than
// the pipeline's push-constant range.
layout(push_constant) uniform SmaaPushConstants {
    uvec2 _frameGlobalContextBufferAddr;
    uvec2 _exposureStateBufferAddr;
    uint  _srcTexture;
    uint  _auxTexture;
    float param;   // 1.0 / render width
    float param2;  // 1.0 / render height
} pc;

// ---------------------------------------------------------------------------
// Misc.

float smaa_luma(vec3 rgb) {
    return dot(sqrt(max(rgb, vec3(0.0))), vec3(0.2126, 0.7152, 0.0722));
}

// Bilinear access for fetching 'e' has a 0.25 offset, and we are interested in
// the R and G edges. Unpacks the values (mad + mul + round).
vec2 smaa_decode_diag_bilinear_access(vec2 e) {
    e.r = e.r * abs(5.0 * e.r - 5.0 * 0.75);
    return round(e);
}

vec4 smaa_decode_diag_bilinear_access(vec4 e) {
    e.rb = e.rb * abs(5.0 * e.rb - 5.0 * 0.75);
    return round(e);
}

// Component-wise conditional move (HLSL SMAAMovc).
vec2 smaa_movc(bvec2 cond, vec2 variable, vec2 value) {
    return mix(variable, value, cond);
}

vec4 smaa_movc(bvec4 cond, vec4 variable, vec4 value) {
    return mix(variable, value, cond);
}

// ---------------------------------------------------------------------------
// Horizontal/vertical search.

// Determines how much length the last search step adds. The search texture is
// flipped vertically, with left and right cases taking half of it horizontally.
float smaa_search_length(sampler2D searchTex, vec2 e, float offset) {
    vec2 scale = SMAA_SEARCHTEX_SIZE * vec2(0.5, -1.0);
    vec2 bias  = SMAA_SEARCHTEX_SIZE * vec2(offset, 1.0);

    scale += vec2(-1.0,  1.0);
    bias  += vec2( 0.5, -0.5);

    // Convert from pixel coordinates to texcoords (the texture is cropped).
    scale *= 1.0 / SMAA_SEARCHTEX_PACKED_SIZE;
    bias  *= 1.0 / SMAA_SEARCHTEX_PACKED_SIZE;

    return textureLod(searchTex, scale * e + bias, 0.0).r;
}

float smaa_search_x_left(sampler2D edgesTex, sampler2D searchTex, vec2 texcoord, float end, vec2 texels) {
    // texcoord has been offset by (-0.25, -0.125) so this samples between
    // edges, fetching four edges at once (@PSEUDO_GATHER4).
    vec2 e = vec2(0.0, 1.0);
    while (texcoord.x > end && e.g > 0.8281 && e.r == 0.0) {
        e = textureLod(edgesTex, texcoord, 0.0).rg;
        texcoord = -vec2(2.0, 0.0) * texels + texcoord;
    }
    float offset = -(255.0 / 127.0) * smaa_search_length(searchTex, e, 0.0) + 3.25;
    return texels.x * offset + texcoord.x;
}

float smaa_search_x_right(sampler2D edgesTex, sampler2D searchTex, vec2 texcoord, float end, vec2 texels) {
    vec2 e = vec2(0.0, 1.0);
    while (texcoord.x < end && e.g > 0.8281 && e.r == 0.0) {
        e = textureLod(edgesTex, texcoord, 0.0).rg;
        texcoord = vec2(2.0, 0.0) * texels + texcoord;
    }
    float offset = -(255.0 / 127.0) * smaa_search_length(searchTex, e, 0.5) + 3.25;
    return -texels.x * offset + texcoord.x;
}

float smaa_search_y_up(sampler2D edgesTex, sampler2D searchTex, vec2 texcoord, float end, vec2 texels) {
    vec2 e = vec2(1.0, 0.0);
    while (texcoord.y > end && e.r > 0.8281 && e.g == 0.0) {
        e = textureLod(edgesTex, texcoord, 0.0).rg;
        texcoord = -vec2(0.0, 2.0) * texels + texcoord;
    }
    float offset = -(255.0 / 127.0) * smaa_search_length(searchTex, e.gr, 0.0) + 3.25;
    return texels.y * offset + texcoord.y;
}

float smaa_search_y_down(sampler2D edgesTex, sampler2D searchTex, vec2 texcoord, float end, vec2 texels) {
    vec2 e = vec2(1.0, 0.0);
    while (texcoord.y < end && e.r > 0.8281 && e.g == 0.0) {
        e = textureLod(edgesTex, texcoord, 0.0).rg;
        texcoord = vec2(0.0, 2.0) * texels + texcoord;
    }
    float offset = -(255.0 / 127.0) * smaa_search_length(searchTex, e.gr, 0.5) + 3.25;
    return -texels.y * offset + texcoord.y;
}

// ---------------------------------------------------------------------------
// Area lookups.

// Rounding prevents precision errors of bilinear filtering.
vec2 smaa_area(sampler2D areaTex, vec2 dist, float e1, float e2, float offset) {
    vec2 texcoord = vec2(SMAA_AREATEX_MAX_DISTANCE, SMAA_AREATEX_MAX_DISTANCE) * round(4.0 * vec2(e1, e2)) + dist;
    texcoord = SMAA_AREATEX_PIXEL_SIZE * texcoord + 0.5 * SMAA_AREATEX_PIXEL_SIZE;
    texcoord.y = SMAA_AREATEX_SUBTEX_SIZE * offset + texcoord.y;
    return textureLod(areaTex, texcoord, 0.0).rg;
}

vec2 smaa_area_diag(sampler2D areaTex, vec2 dist, vec2 e, float offset) {
    vec2 texcoord = vec2(SMAA_AREATEX_MAX_DISTANCE_DIAG, SMAA_AREATEX_MAX_DISTANCE_DIAG) * e + dist;
    texcoord = SMAA_AREATEX_PIXEL_SIZE * texcoord + 0.5 * SMAA_AREATEX_PIXEL_SIZE;

    // Diagonal areas are on the second half of the texture.
    texcoord.x += 0.5;
    texcoord.y += SMAA_AREATEX_SUBTEX_SIZE * offset;
    return textureLod(areaTex, texcoord, 0.0).rg;
}

// ---------------------------------------------------------------------------
// Diagonal search.

vec2 smaa_search_diag_1(sampler2D edgesTex, vec2 texcoord, vec2 dir, vec2 texels, out vec2 e) {
    vec4 coord = vec4(texcoord, -1.0, 1.0);
    vec3 t = vec3(texels, 1.0);
    while (coord.z < float(SMAA_MAX_SEARCH_STEPS_DIAG - 1) && coord.w > 0.9) {
        coord.xyz = t * vec3(dir, 1.0) + coord.xyz;
        e = textureLod(edgesTex, coord.xy, 0.0).rg;
        coord.w = dot(e, vec2(0.5));
    }
    return coord.zw;
}

vec2 smaa_search_diag_2(sampler2D edgesTex, vec2 texcoord, vec2 dir, vec2 texels, out vec2 e) {
    vec4 coord = vec4(texcoord, -1.0, 1.0);
    coord.x += 0.25 * texels.x; // @SearchDiag2Optimization
    vec3 t = vec3(texels, 1.0);
    while (coord.z < float(SMAA_MAX_SEARCH_STEPS_DIAG - 1) && coord.w > 0.9) {
        coord.xyz = t * vec3(dir, 1.0) + coord.xyz;
        e = textureLod(edgesTex, coord.xy, 0.0).rg;
        e = smaa_decode_diag_bilinear_access(e);
        coord.w = dot(e, vec2(0.5));
    }
    return coord.zw;
}

vec2 smaa_calculate_diag_weights(
    sampler2D edgesTex,
    sampler2D areaTex,
    vec2 texcoord,
    vec2 e,
    vec4 subsampleIndices,
    vec2 texels
) {
    vec2 weights = vec2(0.0);

    // Search for the line ends.
    vec4 d;
    vec2 end;
    if (e.r > 0.0) {
        d.xz = smaa_search_diag_1(edgesTex, texcoord, vec2(-1.0,  1.0), texels, end);
        d.x += float(end.y > 0.9);
    } else {
        d.xz = vec2(0.0);
    }
    d.yw = smaa_search_diag_1(edgesTex, texcoord, vec2(1.0, -1.0), texels, end);

    if (d.x + d.y > 2.0) { // d.x + d.y + 1 > 3
        // Fetch the crossing edges.
        vec4 coords = vec4(-d.x + 0.25, d.x, d.y, -d.y - 0.25) * texels.xyxy + texcoord.xyxy;
        vec4 c;
        c.xy = textureLodOffset(edgesTex, coords.xy, 0.0, ivec2(-1,  0)).rg;
        c.zw = textureLodOffset(edgesTex, coords.zw, 0.0, ivec2( 1,  0)).rg;
        // Reference: c.yxwz = SMAADecodeDiagBilinearAccess(c.xyzw). Applying
        // yxwz on assignment is the same as a wzyx swizzle of the decoded value.
        c = smaa_decode_diag_bilinear_access(c).wzyx;

        // Merge crossing edges at each side into a single value.
        vec2 cc = vec2(2.0) * c.xz + c.yw;

        // Remove the crossing edge if we didn't find the end of the line.
        cc = smaa_movc(bvec2(step(0.9, d.zw)), cc, vec2(0.0));

        weights += smaa_area_diag(areaTex, d.xy, cc, subsampleIndices.z);
    }

    // Search for the line ends.
    d.xz = smaa_search_diag_2(edgesTex, texcoord, vec2(-1.0, -1.0), texels, end);
    if (textureLodOffset(edgesTex, texcoord, 0.0, ivec2(1, 0)).r > 0.0) {
        d.yw = smaa_search_diag_2(edgesTex, texcoord, vec2(1.0, 1.0), texels, end);
        d.y += float(end.y > 0.9);
    } else {
        d.yw = vec2(0.0);
    }

    if (d.x + d.y > 2.0) { // d.x + d.y + 1 > 3
        vec4 coords = vec4(-d.x, -d.x, d.y, d.y) * texels.xyxy + texcoord.xyxy;
        vec4 c;
        c.x  = textureLodOffset(edgesTex, coords.xy, 0.0, ivec2(-1,  0)).g;
        c.y  = textureLodOffset(edgesTex, coords.xy, 0.0, ivec2( 0, -1)).r;
        c.zw = textureLodOffset(edgesTex, coords.zw, 0.0, ivec2( 1,  0)).gr;
        vec2 cc = vec2(2.0) * c.xz + c.yw;

        cc = smaa_movc(bvec2(step(0.9, d.zw)), cc, vec2(0.0));

        weights += smaa_area_diag(areaTex, d.xy, cc, subsampleIndices.w).gr;
    }

    return weights;
}

// ---------------------------------------------------------------------------
// Corner detection.

vec2 smaa_detect_horizontal_corner_pattern(sampler2D edgesTex, vec2 weights, vec4 texcoord, vec2 d) {
    vec2 leftRight = step(d.xy, d.yx);
    vec2 rounding = (1.0 - SMAA_CORNER_ROUNDING_NORM) * leftRight;

    // Reduce blending for pixels in the center of a line. Guard the 0/0 case
    // the reference leaves to saturate(NaN).
    float denom = leftRight.x + leftRight.y;
    if (denom > 0.0) {
        rounding /= denom;
    }

    vec2 factor = vec2(1.0);
    factor.x -= rounding.x * textureLodOffset(edgesTex, texcoord.xy, 0.0, ivec2(0,  1)).r;
    factor.x -= rounding.y * textureLodOffset(edgesTex, texcoord.zw, 0.0, ivec2(1,  1)).r;
    factor.y -= rounding.x * textureLodOffset(edgesTex, texcoord.xy, 0.0, ivec2(0, -2)).r;
    factor.y -= rounding.y * textureLodOffset(edgesTex, texcoord.zw, 0.0, ivec2(1, -2)).r;

    return weights * clamp(factor, 0.0, 1.0);
}

vec2 smaa_detect_vertical_corner_pattern(sampler2D edgesTex, vec2 weights, vec4 texcoord, vec2 d) {
    vec2 leftRight = step(d.xy, d.yx);
    vec2 rounding = (1.0 - SMAA_CORNER_ROUNDING_NORM) * leftRight;

    float denom = leftRight.x + leftRight.y;
    if (denom > 0.0) {
        rounding /= denom;
    }

    vec2 factor = vec2(1.0);
    factor.x -= rounding.x * textureLodOffset(edgesTex, texcoord.xy, 0.0, ivec2( 1, 0)).g;
    factor.x -= rounding.y * textureLodOffset(edgesTex, texcoord.zw, 0.0, ivec2( 1, 1)).g;
    factor.y -= rounding.x * textureLodOffset(edgesTex, texcoord.xy, 0.0, ivec2(-2, 0)).g;
    factor.y -= rounding.y * textureLodOffset(edgesTex, texcoord.zw, 0.0, ivec2(-2, 1)).g;

    return weights * clamp(factor, 0.0, 1.0);
}

// ---------------------------------------------------------------------------
// Pass 1: luma edge detection. Returns (horizontal, vertical) edge flags.

vec2 smaa_luma_edge_detection(sampler2D colorTex, vec2 texcoord, vec2 texels) {
    vec4 offset0 = vec4(-1.0, 0.0, 0.0, -1.0) * texels.xyxy + texcoord.xyxy;
    vec4 offset1 = vec4( 1.0, 0.0, 0.0,  1.0) * texels.xyxy + texcoord.xyxy;
    vec4 offset2 = vec4(-2.0, 0.0, 0.0, -2.0) * texels.xyxy + texcoord.xyxy;

    float L      = smaa_luma(textureLod(colorTex, texcoord,  0.0).rgb);
    float Lleft  = smaa_luma(textureLod(colorTex, offset0.xy, 0.0).rgb);
    float Ltop   = smaa_luma(textureLod(colorTex, offset0.zw, 0.0).rgb);

    vec4 delta;
    delta.xy = abs(L - vec2(Lleft, Ltop));
    vec2 edges = step(vec2(SMAA_THRESHOLD), delta.xy);

    // No edge: the caller writes nothing (the target is cleared to zero).
    if (dot(edges, vec2(1.0)) == 0.0) {
        return vec2(-1.0);
    }

    float Lright  = smaa_luma(textureLod(colorTex, offset1.xy, 0.0).rgb);
    float Lbottom = smaa_luma(textureLod(colorTex, offset1.zw, 0.0).rgb);
    delta.zw = abs(L - vec2(Lright, Lbottom));

    vec2 maxDelta = max(delta.xy, delta.zw);

    float Lleftleft = smaa_luma(textureLod(colorTex, offset2.xy, 0.0).rgb);
    float Ltoptop   = smaa_luma(textureLod(colorTex, offset2.zw, 0.0).rgb);
    delta.zw = abs(vec2(Lleft, Ltop) - vec2(Lleftleft, Ltoptop));

    maxDelta = max(maxDelta, delta.zw);
    float finalDelta = max(maxDelta.x, maxDelta.y);
    edges *= step(finalDelta, 2.0 * delta.xy); // SMAA_LOCAL_CONTRAST_ADAPTATION_FACTOR == 2.0

    return edges;
}

// ---------------------------------------------------------------------------
// Pass 2: blending weight calculation. Returns (left, top, bottom, right).

vec4 smaa_blending_weight_calculation(
    sampler2D edgesTex,
    sampler2D areaTex,
    sampler2D searchTex,
    vec2 texcoord,
    vec2 texels
) {
    vec2 pixcoord = texcoord / texels;
    vec2 res = 1.0 / texels; // render-target resolution (SMAA_RT_METRICS.zw)
    vec4 subsampleIndices = vec4(0.0); // SMAA 1x

    // Offsets for the searches (@PSEUDO_GATHER4).
    vec4 offset0 = vec4(-0.25, -0.125, 1.25, -0.125) * texels.xyxy + texcoord.xyxy;
    vec4 offset1 = vec4(-0.125, -0.25, -0.125, 1.25) * texels.xyxy + texcoord.xyxy;
    // Search ends of the loops.
    vec4 offset2 = vec4(-2.0, 2.0, -2.0, 2.0) * float(SMAA_MAX_SEARCH_STEPS) * texels.xxyy +
                   vec4(offset0.xz, offset1.yw);

    vec4 weights = vec4(0.0);

    vec2 e = textureLod(edgesTex, texcoord, 0.0).rg;

    if (e.g > 0.0) { // Edge at north
        // Diagonals have both north and west edges, so searching for them in
        // one of the boundaries is enough.
        weights.rg = smaa_calculate_diag_weights(edgesTex, areaTex, texcoord, e, subsampleIndices, texels);

        // We give priority to diagonals: `weights.r == -weights.g` is true
        // only for the zero sentinel, i.e. when no diagonal pattern was found.
        // Only then do the horizontal/vertical search; otherwise skip it.
        bool no_diagonal = weights.r == -weights.g; // weights.r + weights.g == 0.0
        if (no_diagonal) {
            // Find the distance to the left.
            vec3 coords;
            coords.x = smaa_search_x_left(edgesTex, searchTex, offset0.xy, offset2.x, texels);
            coords.y = offset1.y; // texcoord.y - 0.25 * texels.y (@CROSSING_OFFSET)
            vec2 d;
            d.x = coords.x;

            // Left crossing edges, two at a time using bilinear filtering.
            float e1 = textureLod(edgesTex, coords.xy, 0.0).r;

            // Find the distance to the right.
            coords.z = smaa_search_x_right(edgesTex, searchTex, offset0.zw, offset2.y, texels);
            d.y = coords.z;

            // Distances in pixel units.
            d = abs(round(res.xx * d - pixcoord.xx));

            // The areas texture is compressed quadratically.
            vec2 sqrt_d = sqrt(d);

            float e2 = textureLodOffset(edgesTex, coords.zy, 0.0, ivec2(1, 0)).r;

            weights.rg = smaa_area(areaTex, sqrt_d, e1, e2, subsampleIndices.y);

            // Fix corners.
            coords.y = texcoord.y;
            weights.rg = smaa_detect_horizontal_corner_pattern(edgesTex, weights.rg, coords.xyzy, d);
        } else {
            e.r = 0.0; // Skip vertical processing.
        }
    }

    if (e.r > 0.0) { // Edge at west
        vec2 d;

        // Find the distance to the top.
        vec3 coords;
        coords.y = smaa_search_y_up(edgesTex, searchTex, offset1.xy, offset2.z, texels);
        coords.x = offset0.x; // texcoord.x - 0.25 * texels.x
        d.x = coords.y;

        float e1 = textureLod(edgesTex, coords.xy, 0.0).g;

        // Find the distance to the bottom.
        coords.z = smaa_search_y_down(edgesTex, searchTex, offset1.zw, offset2.w, texels);
        d.y = coords.z;

        d = abs(round(res.yy * d - pixcoord.yy));

        vec2 sqrt_d = sqrt(d);

        float e2 = textureLodOffset(edgesTex, coords.xz, 0.0, ivec2(0, 1)).g;

        weights.ba = smaa_area(areaTex, sqrt_d, e1, e2, subsampleIndices.x);

        coords.x = texcoord.x;
        weights.ba = smaa_detect_vertical_corner_pattern(edgesTex, weights.ba, coords.xyxz, d);
    }

    return weights;
}

// ---------------------------------------------------------------------------
// Pass 3: neighborhood blending.

vec4 smaa_neighborhood_blending(sampler2D colorTex, sampler2D blendTex, vec2 texcoord, vec2 texels) {
    vec4 offset = vec4(1.0, 0.0, 0.0, 1.0) * texels.xyxy + texcoord.xyxy;

    // Fetch the blending weights for the current pixel.
    vec4 a;
    a.x = textureLod(blendTex, offset.xy, 0.0).a; // Right
    a.y = textureLod(blendTex, offset.zw, 0.0).g; // Top
    a.w = textureLod(blendTex, texcoord,  0.0).x; // Left
    a.z = textureLod(blendTex, texcoord,  0.0).z; // Bottom

    if (dot(a, vec4(1.0)) < 1e-5) {
        return textureLod(colorTex, texcoord, 0.0);
    }

    bool h = max(a.x, a.z) > max(a.y, a.w); // max(horizontal) > max(vertical)

    // Calculate the blending offsets.
    vec4 blendingOffset = vec4(0.0, a.y, 0.0, a.w);
    vec2 blendingWeight = a.yw;
    blendingOffset = smaa_movc(bvec4(h), blendingOffset, vec4(a.x, 0.0, a.z, 0.0));
    blendingWeight = smaa_movc(bvec2(h), blendingWeight, a.xz);
    blendingWeight /= dot(blendingWeight, vec2(1.0));

    vec4 blendingCoord = blendingOffset * vec4(texels.xy, -texels.xy) + texcoord.xyxy;

    // Bilinear filtering mixes the current pixel with the chosen neighbor.
    vec4 color = blendingWeight.x * textureLod(colorTex, blendingCoord.xy, 0.0);
    color += blendingWeight.y * textureLod(colorTex, blendingCoord.zw, 0.0);

    return color;
}

#endif
