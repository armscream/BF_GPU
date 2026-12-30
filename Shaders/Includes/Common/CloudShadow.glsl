#ifndef BF_GPU_INCLUDES_COMMON_CLOUD_SHADOW_GLSL
#define BF_GPU_INCLUDES_COMMON_CLOUD_SHADOW_GLSL

// Sampled cloud-shadow transmittance. Reads the baked grids from the frame
// context (bilinear): the near 2 km window first for gap detail, then the far
// 8 km window. The grids bake the active key light (sun by day, moon at night);
// outside both windows, before the first bake, or for other lights, visibility
// is unshadowed instead of evaluating multi-layer cloud FBM per fragment.

#include "FrameGlobalContext.glsl"
#include "Atmosphere.glsl"

// Returns the bilinear grid value, or -1 when the window is unavailable or the
// point is outside it.
float bf_cloud_shadow_grid_value(FrameContextBuffer ctx, vec3 worldPos, bool nearWindow) {
    uint valid = nearWindow ? ctx.data.cloudShadowNearValid : ctx.data.cloudShadowValid;
    uint size = nearWindow ? ctx.data.cloudShadowNearSize : ctx.data.cloudShadowSize;
    if (valid == 0u || size == 0u) return -1.0;
    float extent = max(nearWindow ? ctx.data.cloudShadowNearExtent : ctx.data.cloudShadowExtent, 1.0);
    vec2 origin = nearWindow
        ? vec2(ctx.data.cloudShadowNearOriginX, ctx.data.cloudShadowNearOriginZ)
        : vec2(ctx.data.cloudShadowOriginX, ctx.data.cloudShadowOriginZ);
    vec2 uv = (worldPos.xz - origin) / extent;
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) return -1.0;
    CloudShadowBuffer buf = nearWindow
        ? ctx.data.cloudShadowNearBufferAddr
        : ctx.data.cloudShadowBufferAddr;
    if (!BF_BUFFER_PRESENT(buf)) return -1.0;
    int n = int(size);
    float fsize = float(n);
    vec2 tc = uv * fsize - 0.5;
    ivec2 i0 = ivec2(floor(tc));
    vec2 f = fract(tc);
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

// Baked-grid-only lookup (near then far), clamped to 1 when out of range. Used
// by cheap consumers like the screen-space god-ray mask.
float bf_cloud_shadow_grid(FrameContextBuffer ctx, vec3 worldPos) {
    float value = bf_cloud_shadow_grid_value(ctx, worldPos, true);
    if (value >= 0.0) return value;
    value = bf_cloud_shadow_grid_value(ctx, worldPos, false);
    if (value >= 0.0) return value;
    return 1.0;
}

float bf_cloud_shadow_visibility(
    FrameContextBuffer ctx, vec3 worldPos, vec3 lightDir, Bf_Atmosphere a
) {
    if ((a.flags & 4u) == 0u) return 1.0;
    // Only the active key light direction uses the grids; other lights and
    // points outside both windows fall back to unshadowed instead of evaluating
    // multi-layer cloud FBM per fragment/cell.
    vec3 keyDir = a.sunDir;
    if (a.sunDir.y <= 0.02) {
        vec3 moonDir = bf_atmo_moon_dir(a);
        if (moonDir.y > 0.02) keyDir = moonDir;
    }
    if (dot(lightDir, keyDir) <= 0.75) return 1.0;
    float value = bf_cloud_shadow_grid_value(ctx, worldPos, true);
    if (value >= 0.0) return value;
    value = bf_cloud_shadow_grid_value(ctx, worldPos, false);
    if (value >= 0.0) return value;
    return 1.0;
}

#endif
