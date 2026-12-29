#version 460
#extension GL_GOOGLE_include_directive : require

// FXAA 3.11 quality preset. Samples the render-extent LDR target through the
// static post set's binding 5 and writes the swapchain.
//
// The source is an sRGB target, so texture() returns linearised colour; FXAA
// thresholds/luma are defined in perceptual space, so luma is gamma-encoded
// (sqrt ~= gamma 2.0) before edge detection. Colours are averaged in linear.
//
// Tuned for the quality preset, not the console one: the console preset uses a
// 6-step edge search with subpixel blending pinned at 1.0 and no trim, which
// smears the whole image (especially textured surfaces) at 1080p+.

#include "../../Includes/Core.glsl"
#include "../../Includes/PushConstants/PostPassPC.glsl"

layout(push_constant) uniform PushConstants { PostPassPC pc; };
layout(set = 0, binding = 5) uniform sampler2D ldrSource;

layout(location = 0) in  vec2 outUV;
layout(location = 0) out vec4 outColor;

const float FXAA_CONTRAST_THRESHOLD = 0.0312;
const float FXAA_RELATIVE_THRESHOLD = 0.125;
const float FXAA_SUBPIXEL_BLENDING  = 0.75;
const float FXAA_SUBPIXEL_TRIM      = 0.25;
const float FXAA_EDGE_GUESS         = 8.0;
const int   FXAA_EDGE_STEP_COUNT    = 12;
const float FXAA_EDGE_STEPS[12] = float[12](
    1.0, 1.0, 1.0, 1.0, 1.0, 1.5, 2.0, 2.0, 2.0, 2.0, 4.0, 8.0
);

vec3  fxaa_sample(vec2 uv)  { return textureLod(ldrSource, uv, 0.0).rgb; }
float fxaa_luma(vec3 rgb)   { return dot(sqrt(max(rgb, vec3(0.0))), vec3(0.299, 0.587, 0.114)); }
float fxaa_luma_at(vec2 uv, vec2 texel, vec2 off) { return fxaa_luma(fxaa_sample(uv + texel * off)); }

struct LumaData { float m, n, e, s, w, ne, nw, se, sw, highest, lowest, contrast; };

LumaData fxaa_neighborhood(vec2 uv, vec2 texel) {
    LumaData l;
    l.m  = fxaa_luma_at(uv, texel, vec2( 0.0,  0.0));
    l.n  = fxaa_luma_at(uv, texel, vec2( 0.0,  1.0));
    l.e  = fxaa_luma_at(uv, texel, vec2( 1.0,  0.0));
    l.s  = fxaa_luma_at(uv, texel, vec2( 0.0, -1.0));
    l.w  = fxaa_luma_at(uv, texel, vec2(-1.0,  0.0));
    l.ne = fxaa_luma_at(uv, texel, vec2( 1.0,  1.0));
    l.nw = fxaa_luma_at(uv, texel, vec2(-1.0,  1.0));
    l.se = fxaa_luma_at(uv, texel, vec2( 1.0, -1.0));
    l.sw = fxaa_luma_at(uv, texel, vec2(-1.0, -1.0));
    l.highest = max(max(max(max(l.n, l.e), l.s), l.w), l.m);
    l.lowest  = min(min(min(min(l.n, l.e), l.s), l.w), l.m);
    l.contrast = l.highest - l.lowest;
    return l;
}

bool fxaa_should_skip(LumaData l) {
    return l.contrast < max(FXAA_CONTRAST_THRESHOLD, FXAA_RELATIVE_THRESHOLD * l.highest);
}

float fxaa_pixel_blend(LumaData l) {
    float f = 2.0 * (l.n + l.e + l.s + l.w) + l.ne + l.nw + l.se + l.sw;
    f *= 1.0 / 12.0;
    f = clamp(abs(f - l.m) / l.contrast, 0.0, 1.0);
    float b = smoothstep(0.0, 1.0, f);
    b = b * b;
    // Trim then renormalise: a small amount of the neighbourhood average is
    // dropped so only genuinely non-edge detail gets shifted. Without this
    // every textured region is blurred by up to a full texel.
    b = max(b - FXAA_SUBPIXEL_TRIM, 0.0) / (1.0 - FXAA_SUBPIXEL_TRIM);
    return b * FXAA_SUBPIXEL_BLENDING;
}

struct EdgeData { bool horizontal; float pixel_step; float opposite_luma; float gradient; };

EdgeData fxaa_determine_edge(LumaData l, vec2 texel) {
    EdgeData e;
    float horizontal = abs(l.n + l.s - 2.0 * l.m) * 2.0 +
                       abs(l.ne + l.se - 2.0 * l.e) + abs(l.nw + l.sw - 2.0 * l.w);
    float vertical   = abs(l.e + l.w - 2.0 * l.m) * 2.0 +
                       abs(l.ne + l.nw - 2.0 * l.n) + abs(l.se + l.sw - 2.0 * l.s);
    e.horizontal = horizontal >= vertical;

    float pos = e.horizontal ? l.n : l.e;
    float neg = e.horizontal ? l.s : l.w;
    float pos_g = abs(pos - l.m), neg_g = abs(neg - l.m);
    e.pixel_step = e.horizontal ? texel.y : texel.x;
    if (pos_g < neg_g) { e.pixel_step = -e.pixel_step; e.opposite_luma = neg; e.gradient = neg_g; }
    else               { e.opposite_luma = pos; e.gradient = pos_g; }
    return e;
}

float fxaa_edge_blend(vec2 uv, vec2 texel, LumaData l, EdgeData e, int step_count) {
    vec2 edge_uv = uv, edge_step;
    if (e.horizontal) { edge_uv.y += e.pixel_step * 0.5; edge_step = vec2(texel.x, 0.0); }
    else              { edge_uv.x += e.pixel_step * 0.5; edge_step = vec2(0.0, texel.y); }

    float edge_luma = (l.m + e.opposite_luma) * 0.5;
    float gradient_threshold = e.gradient * 0.25;

    vec2 puv = edge_uv + edge_step * FXAA_EDGE_STEPS[0];
    float p_delta = fxaa_luma(fxaa_sample(puv)) - edge_luma;
    bool p_end = abs(p_delta) >= gradient_threshold;
    for (int i = 1; i < step_count && !p_end; i++) {
        puv += edge_step * FXAA_EDGE_STEPS[i];
        p_delta = fxaa_luma(fxaa_sample(puv)) - edge_luma;
        p_end = abs(p_delta) >= gradient_threshold;
    }
    if (!p_end) puv += edge_step * FXAA_EDGE_GUESS;

    vec2 nuv = edge_uv - edge_step * FXAA_EDGE_STEPS[0];
    float n_delta = fxaa_luma(fxaa_sample(nuv)) - edge_luma;
    bool n_end = abs(n_delta) >= gradient_threshold;
    for (int i = 1; i < step_count && !n_end; i++) {
        nuv -= edge_step * FXAA_EDGE_STEPS[i];
        n_delta = fxaa_luma(fxaa_sample(nuv)) - edge_luma;
        n_end = abs(n_delta) >= gradient_threshold;
    }
    if (!n_end) nuv -= edge_step * FXAA_EDGE_GUESS;

    float p_distance = e.horizontal ? (puv.x - uv.x) : (puv.y - uv.y);
    float n_distance = e.horizontal ? (uv.x - nuv.x) : (uv.y - nuv.y);

    float shortest; bool delta_sign;
    if (p_distance <= n_distance) { shortest = p_distance; delta_sign = p_delta >= 0.0; }
    else                          { shortest = n_distance; delta_sign = n_delta >= 0.0; }

    if (delta_sign == (l.m - edge_luma >= 0.0)) return 0.0;
    float denom = p_distance + n_distance;
    if (denom <= 1e-5) return 0.0;
    return 0.5 - shortest / denom;
}

void main() {
    vec2 texel = vec2(pc.param, pc.param2);
    vec2 uv = outUV;

    	// The console-style path only shortens the edge search; subpixel blending
    	// is cheap (no extra fetches) and is kept so textured surfaces do not smear.
    	int step_count = (pc.flags & BF_POST_FLAG_FXAA_LOW) != 0u ? 6 : FXAA_EDGE_STEP_COUNT;
    	bool sharpen_only = (pc.flags & BF_POST_FLAG_FXAA_SHARPEN_ONLY) != 0u;

    	if (!sharpen_only) {
    		LumaData luma = fxaa_neighborhood(uv, texel);
    		if (!fxaa_should_skip(luma)) {
    			float pixel_blend = fxaa_pixel_blend(luma);
    			EdgeData edge = fxaa_determine_edge(luma, texel);
    			float edge_blend = fxaa_edge_blend(uv, texel, luma, edge, step_count);
    			float final_blend = max(pixel_blend, edge_blend);
    			if (edge.horizontal) uv.y += edge.pixel_step * final_blend;
    			else                 uv.x += edge.pixel_step * final_blend;
    		}
    	}
    vec3 colour = fxaa_sample(uv);
    if ((pc.flags & BF_POST_FLAG_FXAA_SHARPEN) != 0u) {
        // RCAS-style unsharp mask on the upscaled resolve, luminance-clamped so
        // it restores edge contrast without ringing.
        vec3 n = fxaa_sample(uv + vec2(0.0, texel.y));
        vec3 s = fxaa_sample(uv - vec2(0.0, texel.y));
        vec3 e = fxaa_sample(uv + vec2(texel.x, 0.0));
        vec3 w = fxaa_sample(uv - vec2(texel.x, 0.0));
        vec3 blur = (n + s + e + w) * 0.25;
        vec3 delta = colour - blur;
        float luma = max(dot(colour, vec3(0.2126, 0.7152, 0.0722)), 1e-4);
        float limit = 0.25 * luma;
        delta = clamp(delta, vec3(-limit), vec3(limit));
        colour = max(colour + delta * 0.35, vec3(0.0));
    }
    outColor = vec4(colour, 1.0);
}
