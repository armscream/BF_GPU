#version 460
#extension GL_GOOGLE_include_directive : require

// CMAA2 pass 3: resolve. Evaluates the local simple (L-shaped) blend and folds
// in the deferred Z-shape proposals for this pixel's 2x2 quad, then writes the
// linear result to the sRGB swapchain (the hardware performs the encode).

#include "../../Includes/CMAA2.glsl"

layout(location = 0) in  vec2 outUV;
layout(location = 0) out vec4 outColor;

void main() {
    ivec2 p = ivec2(floor(outUV * vec2(float(pc.width), float(pc.height))));
    p = cmaa2_clamp(p);

    vec3 center = cmaa2_load_source(p);
    vec4 edges = cmaa2_unpack_edges(cmaa2_load_edge(p));

    vec4 accum = vec4(0.0);

    // Simple shape: written locally, exactly one proposal for this pixel.
    if (cmaa2_is_candidate(edges)) {
        vec4 edgesLeft   = cmaa2_unpack_edges(cmaa2_load_edge(p + ivec2(-1,  0)));
        vec4 edgesRight  = cmaa2_unpack_edges(cmaa2_load_edge(p + ivec2( 1,  0)));
        vec4 edgesTop    = cmaa2_unpack_edges(cmaa2_load_edge(p + ivec2( 0, -1)));
        vec4 edgesBottom = cmaa2_unpack_edges(cmaa2_load_edge(p + ivec2( 0,  1)));

        vec4 blendVal = cmaa2_compute_simple_shape_blend_values(
            edges, edgesLeft, edgesRight, edgesTop, edgesBottom, true);

        float fourWeightSum = dot(blendVal, vec4(1.0));
        float centerWeight = 1.0 - fourWeightSum;

        vec3 simpleColor = center * centerWeight;
        if (blendVal.x > 0.0) simpleColor += blendVal.x * cmaa2_load_source(p + ivec2(-1, 0));
        if (blendVal.y > 0.0) simpleColor += blendVal.y * cmaa2_load_source(p + ivec2( 0, -1));
        if (blendVal.z > 0.0) simpleColor += blendVal.z * cmaa2_load_source(p + ivec2( 1, 0));
        if (blendVal.w > 0.0) simpleColor += blendVal.w * cmaa2_load_source(p + ivec2( 0, 1));

        accum += vec4(simpleColor * CMAA2_SIMPLE_WEIGHT, CMAA2_SIMPLE_WEIGHT);
    }

    // Deferred Z-shape proposals for this quad.
    uint quadIdx  = cmaa2_block_index(p);
    uint offsetXY = uint(((p.y & 1) << 1) | (p.x & 1));
    uint head = cmaa2_heads[quadIdx];

    for (uint i = 0u; head != 0xFFFFFFFFu && i < 32u; ++i) {
        uint itemIndex  = head & 0x03FFFFFFu;
        uint itemOffset = (head >> 30) & 0x03u;
        bool isComplex  = ((head >> 26) & 0x01u) != 0u;

        uvec2 item = cmaa2_items[itemIndex];
        head = item.x;

        if (itemOffset == offsetXY) {
            vec3 color = cmaa2_unpack_color(item.y);
            float weight = isComplex ? CMAA2_COMPLEX_WEIGHT : CMAA2_SIMPLE_WEIGHT;
            accum += vec4(color * weight, weight);
        }
    }

    vec3 result = accum.a > 0.0 ? accum.rgb / accum.a : center;
    outColor = vec4(result, 1.0);
}
