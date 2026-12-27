#ifndef BF_GPU_INCLUDES_UTILS_LOD_FADE_GLSL
#define BF_GPU_INCLUDES_UTILS_LOD_FADE_GLSL

// Dithered LOD transition support. Inside a narrow screen-size band the geometry
// culling emits both the selected LOD and the next coarser baked LOD. Each draw
// carries a per-instance fade value: bit 31 marks the coarse side, the low eight
// bits quantize how far into the band the instance is. Each side keeps a
// complementary screen-door pattern, so the transition dissolves instead of
// popping and every pixel is covered by exactly one level.
//
// The fade lives in GpuInstanceMeta.pad (see Common/Model.glsl); the traditional
// vertex forwards it to the fragment, which applies the discard. Traditional.frag
// and TraditionalDepth.frag must use the same test so the depth prepass and the
// shading pass agree on which level won a pixel.

#define BF_LOD_FADE_COARSE_BIT 31u
#define BF_LOD_FADE_THRESHOLD_MASK 0xFFu
// Bits 8..30 carry the model mesh-instance index (0 for legacy models).
#define BF_LOD_FADE_MESH_SHIFT 8u
#define BF_LOD_FADE_MESH_MASK 0x7FFFFFu

// Ordered 4x4 Bayer dither in [0, 1). A spatially fixed pattern keeps the
// crossfade stable under camera motion; an IGN noise would shimmer.
float bf_lod_bayer4(vec2 fragCoord) {
    const float m[16] = float[16](
         0.0,  8.0,  2.0, 10.0,
        12.0,  4.0, 14.0,  6.0,
         3.0, 11.0,  1.0,  9.0,
        15.0,  7.0, 13.0,  5.0);
    uvec2 p = uvec2(max(fragCoord, vec2(0.0))) & uvec2(3u);
    return (m[p.y * 4u + p.x] + 0.5) * (1.0 / 16.0);
}

// bf_lod_fade_discard reports whether this fragment loses to the other LOD.
// A zero threshold disables the test (outside any transition band).
bool bf_lod_fade_discard(uint fade, vec2 fragCoord) {
    uint threshold = fade & BF_LOD_FADE_THRESHOLD_MASK;
    if (threshold == 0u) return false;

    float t = float(threshold) * (1.0 / 255.0);
    float d = bf_lod_bayer4(fragCoord);
    bool coarse = (fade & (1u << BF_LOD_FADE_COARSE_BIT)) != 0u;
    // Fine keeps where the dither is at or above the threshold; the coarse side
    // keeps the complement, so their union is full coverage.
    return coarse ? (d >= t) : (d < t);
}

#endif
