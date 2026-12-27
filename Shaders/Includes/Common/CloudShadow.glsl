#ifndef BF_GPU_INCLUDES_COMMON_CLOUD_SHADOW_GLSL
#define BF_GPU_INCLUDES_COMMON_CLOUD_SHADOW_GLSL

// Sampled cloud-shadow transmittance. Reads the baked 512x512 grid from the
// frame context (bilinear, clamped to the window) and falls back to the
// per-fragment analytic cloud visibility outside the window, when the bake is
// unavailable, or for lights that are not the baked sun (the moon).

#include "FrameGlobalContext.glsl"
#include "Atmosphere.glsl"

float bf_cloud_shadow_visibility(
    FrameContextBuffer ctx, vec3 worldPos, vec3 lightDir, Bf_Atmosphere a
) {
    if ((a.flags & 4u) == 0u) return 1.0;
    if (ctx.data.cloudShadowValid != 0u && ctx.data.cloudShadowSize > 0u &&
        BF_BUFFER_PRESENT(ctx.data.cloudShadowBufferAddr) &&
        dot(lightDir, a.sunDir) > 0.75) {
        float extent = max(ctx.data.cloudShadowExtent, 1.0);
        vec2 rel = worldPos.xz - vec2(ctx.data.cloudShadowOriginX, ctx.data.cloudShadowOriginZ);
        vec2 uv = rel / extent;
        if (uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0) {
            int n = int(ctx.data.cloudShadowSize);
            float fsize = float(n);
            vec2 tc = uv * fsize - 0.5;
            ivec2 i0 = ivec2(floor(tc));
            vec2 f = fract(tc);
            CloudShadowBuffer buf = ctx.data.cloudShadowBufferAddr;
            int x0 = clamp(i0.x, 0, n - 1);
            int y0 = clamp(i0.y, 0, n - 1);
            int x1 = clamp(i0.x + 1, 0, n - 1);
            int y1 = clamp(i0.y + 1, 0, n - 1);
            float v00 = buf.data[y0 * n + x0];
            float v10 = buf.data[y0 * n + x1];
            float v01 = buf.data[y1 * n + x0];
            float v11 = buf.data[y1 * n + x1];
            return mix(mix(v00, v10, f.x), mix(v01, v11, f.x), f.y);
        }
    }
    return bf_atmo_cloud_shadow_visibility(worldPos, lightDir, a);
}

#endif
