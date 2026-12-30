#ifndef BF_GPU_INCLUDES_UTILS_OCCLUSION_GLSL
#define BF_GPU_INCLUDES_UTILS_OCCLUSION_GLSL

#include "../Common/Camera.glsl"

#define INFINITE_SCREEN_SIZE 100000

// Normalized-depth margin for the conservative occludee test (~1 m at 1 km),
// large enough that borderline distances do not flip between pyramid slots.
#define BF_HZB_CONSERVATIVE_DEPTH_MARGIN 0.001

// The Hi-Z image is stored top-down (Vulkan depth row order), while the
// projected UV bounds from ProjectSpherePerspective are y-up. Flip at the
// single sample site so the two conventions cannot drift apart.
float SampleDepthPyramidTopDown(sampler2D pyramid, vec2 uvYUp, float lod) {
    return textureLod(pyramid, vec2(uvYUp.x, 1.0 - uvYUp.y), lod).r;
}

// Zeux Approximate Sphere Projection (Változatlan)
bool ProjectSpherePerspective(vec3 viewCenter, float radius, mat4 proj, float near, out vec4 uvBounds) {
    if (-viewCenter.z - radius < near) return false;
    vec2 cx = vec2(viewCenter.x, -viewCenter.z);
    vec2 vx = vec2(sqrt(dot(cx, cx) - radius * radius), radius);
    vec2 minx = mat2(vx.x, vx.y, -vx.y, vx.x) * cx;
    vec2 maxx = mat2(vx.x, -vx.y, vx.y, vx.x) * cx;
    vec2 cy = vec2(viewCenter.y, -viewCenter.z);
    vec2 vy = vec2(sqrt(dot(cy, cy) - radius * radius), radius);
    vec2 miny = mat2(vy.x, vy.y, -vy.y, vy.x) * cy;
    vec2 maxy = mat2(vy.x, -vy.y, vy.y, vy.x) * cy;
    float p00 = abs(proj[0][0]);
    float p11 = abs(proj[1][1]);

    uvBounds = vec4(minx.x / minx.y * p00, miny.x / miny.y * p11, 
                    maxx.x / maxx.y * p00, maxy.x / maxy.y * p11);
    uvBounds = uvBounds * 0.5 + 0.5;

    return true;
}

bool ProjectSphereOrtho(vec3 worldCenter, float worldRadius, mat4 viewProj, out vec4 cascadeUVBounds, out float closestZ) {
    vec4 clipCenter = viewProj * vec4(worldCenter, 1.0);
    
    // Scale radius using orthographic projection matrix extents
    float radiusNDC_X = worldRadius * abs(viewProj[0][0]);
    float radiusNDC_Y = worldRadius * abs(viewProj[1][1]);
    float maxRadiusNDC = max(radiusNDC_X, radiusNDC_Y);

    vec2 ndcMin = clipCenter.xy - maxRadiusNDC;
    vec2 ndcMax = clipCenter.xy + maxRadiusNDC;

    // Map NDC [-1, 1] to UV [0, 1]
    cascadeUVBounds = vec4(ndcMin * 0.5 + 0.5, ndcMax * 0.5 + 0.5);

    // Calculate closest Z (Vulkan: 0.0 near, 1.0 far)
    float radiusNDC_Z = worldRadius * abs(viewProj[2][2]);
    closestZ = clipCenter.z - radiusNDC_Z;

    return true;
}

float CalculateSphereScreenSizePerspective(vec3 worldCenter, float radius, mat4 view, mat4 proj, float near, vec2 screenRes) {
    vec3 viewCenter = (view * vec4(worldCenter, 1.0)).xyz;
    vec4 uvBounds;
    if (ProjectSpherePerspective(viewCenter, radius, proj, near, uvBounds)) {
        vec2 sizeInPixels = (vec2(uvBounds.zw) - vec2(uvBounds.xy)) * screenRes;
        return max(sizeInPixels.x, sizeInPixels.y);
    }
    return INFINITE_SCREEN_SIZE;
}

float CalculateSphereScreenSizeOrtho(vec3 worldCenter, float radius, mat4 viewProj, vec2 screenRes) {
    vec4 uvBounds;
    float closestZ;
    if (ProjectSphereOrtho(worldCenter, radius, viewProj, uvBounds, closestZ)) {
        vec2 sizeInPixels = (vec2(uvBounds.zw) - vec2(uvBounds.xy)) * screenRes;
        return max(sizeInPixels.x, sizeInPixels.y);
    }
    return INFINITE_SCREEN_SIZE;
}

bool IsSphereOccludedPerspective(vec3 worldCenter, float radius, mat4 view, mat4 proj, float zNear,
float zFar, sampler2D depthPyramid, vec2 screenRes, bool enableDepthOcclusion, out float outScreenSizePixels) {
    outScreenSizePixels = INFINITE_SCREEN_SIZE;
    vec3 viewCenter = (view * vec4(worldCenter, 1.0)).xyz;
    vec4 uv;

    if (ProjectSpherePerspective(viewCenter, radius, proj, zNear, uv)) {
        vec2 sizeInPixels = (vec2(uv.zw) - vec2(uv.xy)) * screenRes;
        outScreenSizePixels = max(sizeInPixels.x, sizeInPixels.y);

        if (outScreenSizePixels < 1.0) return true;

        if (enableDepthOcclusion) {
            float lod = max(0.0, ceil(log2(outScreenSizePixels * 0.5)));
            // Conservative footprint test. At this LOD the projected bounds
            // span at most 2x2 texels, so sampling the four corners covers
            // the footprint; rejecting only behind the FARTHEST of the four
            // keeps an object whose bounds extend past one fully covered
            // tile into a visible gap. A single centre sample would cull
            // those (the "see-through facade" regression on atlanta).
            vec2 uvMin = uv.xy;
            vec2 uvMax = uv.zw;
            float d0 = SampleDepthPyramidTopDown(depthPyramid, uvMin, lod);
            float d1 = SampleDepthPyramidTopDown(depthPyramid, vec2(uvMax.x, uvMin.y), lod);
            float d2 = SampleDepthPyramidTopDown(depthPyramid, vec2(uvMin.x, uvMax.y), lod);
            float d3 = SampleDepthPyramidTopDown(depthPyramid, uvMax, lod);
            float maxDepth = max(max(d0, d1), max(d2, d3));

            float sphereClosestDepth = -viewCenter.z - radius;
            float normalizedDepth = (sphereClosestDepth - zNear) / (zFar - zNear);

            return normalizedDepth > maxDepth;
        }
    }
    return false;
}

// Conservative AABB HZB test. The box is kept when any corner is behind the
// near plane, and the screen footprint samples the farthest of four HZB
// texels, so a box straddling a visible gap is never rejected.
bool IsAABBOccludedPerspective(vec3 worldMin, vec3 worldMax, mat4 view, mat4 proj, float zNear, float zFar, sampler2D depthPyramid, vec2 screenRes, bool enableDepthOcclusion, out float outScreenSizePixels) {
    outScreenSizePixels = INFINITE_SCREEN_SIZE;
    if (!enableDepthOcclusion) return false;

    vec3 corners[8] = vec3[8](
        vec3(worldMin.x, worldMin.y, worldMin.z),
        vec3(worldMax.x, worldMin.y, worldMin.z),
        vec3(worldMin.x, worldMax.y, worldMin.z),
        vec3(worldMax.x, worldMax.y, worldMin.z),
        vec3(worldMin.x, worldMin.y, worldMax.z),
        vec3(worldMax.x, worldMin.y, worldMax.z),
        vec3(worldMin.x, worldMax.y, worldMax.z),
        vec3(worldMax.x, worldMax.y, worldMax.z));

    vec2 uvMin = vec2(1e30);
    vec2 uvMax = vec2(-1e30);
    float nearest = 1e30;
    for (int i = 0; i < 8; ++i) {
        vec3 v = (view * vec4(corners[i], 1.0)).xyz;
        if (-v.z <= zNear) return false;
        vec4 clip = proj * vec4(v, 1.0);
        vec2 ndc = clip.xy / clip.w;
        // proj is the Vulkan projection with a flipped Y, so ndc.y is already
        // top-down (v = 0 at the top). ProjectSpherePerspective instead yields
        // y-up UVs, and SampleDepthPyramidTopDown expects y-up. Un-flip here so
        // the box samples the pyramid upright instead of vertically mirrored
        // (which falsely culled far terrain when looking down).
        vec2 uv = vec2(ndc.x, -ndc.y) * 0.5 + 0.5;
        uvMin = min(uvMin, uv);
        uvMax = max(uvMax, uv);
        nearest = min(nearest, (-v.z - zNear) / (zFar - zNear));
    }

    uvMin = clamp(uvMin, vec2(0.0), vec2(1.0));
    uvMax = clamp(uvMax, vec2(0.0), vec2(1.0));
    vec2 sizePx = (uvMax - uvMin) * screenRes;
    outScreenSizePixels = max(sizePx.x, sizePx.y);
    if (outScreenSizePixels < 1.0) return true;

    float lod = max(0.0, ceil(log2(outScreenSizePixels * 0.5)));
    float d0 = SampleDepthPyramidTopDown(depthPyramid, uvMin, lod);
    float d1 = SampleDepthPyramidTopDown(depthPyramid, vec2(uvMax.x, uvMin.y), lod);
    float d2 = SampleDepthPyramidTopDown(depthPyramid, vec2(uvMin.x, uvMax.y), lod);
    float d3 = SampleDepthPyramidTopDown(depthPyramid, uvMax, lod);
    float maxDepth = max(max(d0, d1), max(d2, d3));

    return nearest > maxDepth + 1e-5;
}

// Conservative AABB HZB test for large occludee surfaces (terrain). Compared to
// IsAABBOccludedPerspective it:
//  - keeps any box whose projected bounds cross the screen border (clamping
//    makes the sampled footprint unreliable there, which dropped visible chunks
//    at the edges),
//  - never rejects sub-pixel boxes (a distant sliver hovering around one pixel
//    flickers in and out between pyramid slots),
//  - requires the box to be clearly behind the occluder by `depthMargin`
//    (normalized depth) so borderline distances do not flicker.
bool IsAABBOccludedPerspectiveConservative(vec3 worldMin, vec3 worldMax, mat4 view, mat4 proj, float zNear, float zFar, sampler2D depthPyramid, vec2 screenRes, float depthMargin) {
    vec3 corners[8] = vec3[8](
        vec3(worldMin.x, worldMin.y, worldMin.z),
        vec3(worldMax.x, worldMin.y, worldMin.z),
        vec3(worldMin.x, worldMax.y, worldMin.z),
        vec3(worldMax.x, worldMax.y, worldMin.z),
        vec3(worldMin.x, worldMin.y, worldMax.z),
        vec3(worldMax.x, worldMin.y, worldMax.z),
        vec3(worldMin.x, worldMax.y, worldMax.z),
        vec3(worldMax.x, worldMax.y, worldMax.z));

    vec2 uvMin = vec2(1e30);
    vec2 uvMax = vec2(-1e30);
    float nearest = 1e30;
    for (int i = 0; i < 8; ++i) {
        vec3 v = (view * vec4(corners[i], 1.0)).xyz;
        if (-v.z <= zNear) return false;
        vec4 clip = proj * vec4(v, 1.0);
        vec2 ndc = clip.xy / clip.w;
        // proj is the Vulkan projection with a flipped Y, so ndc.y is already
        // top-down (v = 0 at the top). SampleDepthPyramidTopDown expects y-up
        // UVs (as ProjectSpherePerspective produces), so un-flip to keep the
        // box sampling the pyramid upright instead of vertically mirrored.
        vec2 uv = vec2(ndc.x, -ndc.y) * 0.5 + 0.5;
        uvMin = min(uvMin, uv);
        uvMax = max(uvMax, uv);
        nearest = min(nearest, (-v.z - zNear) / (zFar - zNear));
    }

    // Any box that crosses the screen border is kept: the clamped footprint at
    // the edge under-samples and was rejecting visible edge chunks.
    if (uvMin.x < 0.0 || uvMin.y < 0.0 || uvMax.x > 1.0 || uvMax.y > 1.0) return false;

    vec2 uvMinC = clamp(uvMin, vec2(0.0), vec2(1.0));
    vec2 uvMaxC = clamp(uvMax, vec2(0.0), vec2(1.0));
    vec2 sizePx = (uvMaxC - uvMinC) * screenRes;
    float footprint = max(sizePx.x, sizePx.y);
    // +1 avoids log2(0) without reintroducing a sub-pixel cull.
    float lod = max(0.0, ceil(log2(footprint * 0.5 + 1.0)));
    float d0 = SampleDepthPyramidTopDown(depthPyramid, uvMinC, lod);
    float d1 = SampleDepthPyramidTopDown(depthPyramid, vec2(uvMaxC.x, uvMinC.y), lod);
    float d2 = SampleDepthPyramidTopDown(depthPyramid, vec2(uvMinC.x, uvMaxC.y), lod);
    float d3 = SampleDepthPyramidTopDown(depthPyramid, uvMaxC, lod);
    float maxDepth = max(max(d0, d1), max(d2, d3));

    return nearest > maxDepth + depthMargin;
}

// Depth margin for the fresh-pyramid AABB test. The pyramid is rebuilt from this
// frame's own depth (depth prepass), so no stale-viewpoint gap needs absorbing
// and the margin stays tight.
#define BF_HZB_FRESH_DEPTH_MARGIN 0.0001

// MaxDepthOverScreenRect returns a conservative upper bound on the linear depth
// over the screen-space rect [uvMin, uvMax] (y-up projected UVs). It picks a mip
// whose texels cover the rect with at most ~128 blocks and samples every block
// overlapping the rect. Taking four corners at the coarsest mip that fits the
// rect in 2x2 texels lets each sample bleed up to half the rect's size into
// outside pixels (far terrain or sky beside an occluder silhouette), which
// defeats occlusion for surfaces just inside that silhouette; this query keeps
// the outside-rect bleed to at most one block of the finer mip.
float MaxDepthOverScreenRect(sampler2D pyramid, vec2 uvMin, vec2 uvMax, vec2 screenRes) {
    // Convert y-up projected UVs to the pyramid's top-down texel grid.
    vec2 pxMin = clamp(vec2(uvMin.x, 1.0 - uvMax.y) * screenRes, vec2(0.0), screenRes);
    vec2 pxMax = clamp(vec2(uvMax.x, 1.0 - uvMin.y) * screenRes, vec2(0.0), screenRes);
    vec2 span = max(pxMax - pxMin, vec2(1.0));

    float targetBlock = max(sqrt((span.x * span.y) / 64.0), 1.0);
    int lod = int(clamp(floor(log2(targetBlock)), 0.0, 20.0));
    int baseW = max(int(screenRes.x), 1);
    int baseH = max(int(screenRes.y), 1);
    ivec2 i0 = ivec2(0), i1 = ivec2(0), dim = ivec2(1);
    for (int iter = 0; iter < 8; ++iter) {
        int blockSize = 1 << lod;
        dim = ivec2(max(baseW >> lod, 1), max(baseH >> lod, 1));
        i0 = clamp(ivec2(floor(pxMin / float(blockSize))), ivec2(0), dim - 1);
        i1 = clamp(ivec2(floor((pxMax - vec2(1e-3)) / float(blockSize))), ivec2(0), dim - 1);
        i1 = max(i1, i0);
        ivec2 count = i1 - i0 + 1;
        if (count.x * count.y <= 128 || lod >= 20) break;
        lod += 1;
    }

    // The sampler is nearest and max_lod covers every level, so texelFetch reads
    // the same block maxima as the normalized lookup without filter/clamp math.
    // Four accumulators expose independent fetches to the scheduler.
    float maxDepth = 0.0;
    float m1 = 0.0;
    float m2 = 0.0;
    float m3 = 0.0;
    for (int y = i0.y; y <= i1.y; ++y) {
        int x = i0.x;
        for (; x + 3 <= i1.x; x += 4) {
            float a = texelFetch(pyramid, ivec2(x + 0, y), lod).r;
            float b = texelFetch(pyramid, ivec2(x + 1, y), lod).r;
            float c = texelFetch(pyramid, ivec2(x + 2, y), lod).r;
            float d = texelFetch(pyramid, ivec2(x + 3, y), lod).r;
            maxDepth = max(maxDepth, a);
            m1 = max(m1, b);
            m2 = max(m2, c);
            m3 = max(m3, d);
        }
        for (; x <= i1.x; ++x) {
            maxDepth = max(maxDepth, texelFetch(pyramid, ivec2(x, y), lod).r);
        }
    }
    return max(maxDepth, max(max(m1, m2), m3));
}

// Projects the eight AABB corners to the y-up clamped UV rect and the nearest
// normalized depth.
bool AABBProjectToRect(
    vec3 worldMin, vec3 worldMax, mat4 view, mat4 proj, float zNear, float zFar,
    out vec2 uvMinC, out vec2 uvMaxC, out float nearest
) {
    vec3 corners[8] = vec3[8](
        vec3(worldMin.x, worldMin.y, worldMin.z),
        vec3(worldMax.x, worldMin.y, worldMin.z),
        vec3(worldMin.x, worldMax.y, worldMin.z),
        vec3(worldMax.x, worldMax.y, worldMin.z),
        vec3(worldMin.x, worldMin.y, worldMax.z),
        vec3(worldMax.x, worldMin.y, worldMax.z),
        vec3(worldMin.x, worldMax.y, worldMax.z),
        vec3(worldMax.x, worldMax.y, worldMax.z));

    vec2 uvMin = vec2(1e30);
    vec2 uvMax = vec2(-1e30);
    nearest = 1e30;
    for (int i = 0; i < 8; ++i) {
        vec3 v = (view * vec4(corners[i], 1.0)).xyz;
        if (-v.z <= zNear) return false;
        vec4 clip = proj * vec4(v, 1.0);
        vec2 ndc = clip.xy / clip.w;
        // proj is the Vulkan projection (flipped Y); SampleDepthPyramidTopDown
        // expects y-up UVs, so un-flip here.
        vec2 uv = vec2(ndc.x, -ndc.y) * 0.5 + 0.5;
        uvMin = min(uvMin, uv);
        uvMax = max(uvMax, uv);
        nearest = min(nearest, (-v.z - zNear) / (zFar - zNear));
    }

    // Border-crossing boxes are tested on their clamped on-screen footprint:
    // off-screen pixels cannot pop, and the rect query below still bounds every
    // visible pixel's depth.
    uvMinC = clamp(uvMin, vec2(0.0), vec2(1.0));
    uvMaxC = clamp(uvMax, vec2(0.0), vec2(1.0));
    return true;
}

// AABB vs the *current-frame* Hi-Z pyramid. Same corner projection and border
// handling as the conservative test, but the tight fresh margin lets it reject
// geometry that the conservative stale-pyramid test has to keep. Kept aligned
// with the prepass cull list (no sub-pixel reject) so the prepass depth contains
// every shade-visible box for the EQUAL depth test.
bool IsAABBOccludedPerspectiveFresh(vec3 worldMin, vec3 worldMax, mat4 view, mat4 proj, float zNear, float zFar, sampler2D depthPyramid, vec2 screenRes) {
    vec2 uvMinC, uvMaxC;
    float nearest;
    if (!AABBProjectToRect(worldMin, worldMax, view, proj, zNear, zFar, uvMinC, uvMaxC, nearest)) return false;

    float maxDepth = MaxDepthOverScreenRect(depthPyramid, uvMinC, uvMaxC, screenRes);

    return nearest > maxDepth + BF_HZB_FRESH_DEPTH_MARGIN;
}

// IsAABBOccludedByMode picks the AABB occlusion test for the frame's Hi-Z state:
//   0 = fresh pyramid (this frame's depth prepass) -> tight test
//   1 = occlusion disabled (prepass cull)
//   2 = stale pyramid (MAX_FRAMES_IN_FLIGHT-old) -> conservative test
bool IsAABBOccludedByMode(vec3 worldMin, vec3 worldMax, mat4 view, mat4 proj, float zNear, float zFar, sampler2D depthPyramid, vec2 screenRes, uint mode) {
    if (mode == 1u) return false;
    // Robustness: a degenerate or non-finite AABB (a collider that was never
    // filled, an empty/zero-size cell, a bad streamed bound) projects to NaN/
    // inverted bounds and can thrash the HZB test. A box we cannot trust must
    // never be culled, so keep it. This applies to both the full-cell (model)
    // collider and the individual submesh (bmesh) collider, which share this
    // entry point.
    if (any(isnan(worldMin)) || any(isnan(worldMax)) ||
        any(isinf(worldMin)) || any(isinf(worldMax)) ||
        any(lessThan(worldMax, worldMin))) {
        return false;
    }
    if (mode == 0u) return IsAABBOccludedPerspectiveFresh(
        worldMin, worldMax, view, proj, zNear, zFar, depthPyramid, screenRes);
    return IsAABBOccludedPerspectiveConservative(
        worldMin, worldMax, view, proj, zNear, zFar, depthPyramid, screenRes,
        BF_HZB_CONSERVATIVE_DEPTH_MARGIN);
}

bool IsSphereOccludedOrtho(vec3 worldCenter, float radius, mat4 viewProj, sampler2D depthPyramid, vec2 screenRes, bool enableDepthOcclusion, out float outScreenSizePixels) {
    vec4 uv;
    float closestZ;
    outScreenSizePixels = INFINITE_SCREEN_SIZE;

    if (ProjectSphereOrtho(worldCenter, radius, viewProj, uv, closestZ)) {
        vec2 sizeInPixels = (vec2(uv.zw) - vec2(uv.xy)) * screenRes;
        outScreenSizePixels = max(sizeInPixels.x, sizeInPixels.y);

        if (outScreenSizePixels < 1.0) 
            return true;

        if (enableDepthOcclusion) {
            float lod = max(0.0, ceil(log2(outScreenSizePixels * 0.5)));
            vec2 centerUV = (uv.xy + uv.zw) * 0.5;
            float maxDepth = textureLod(depthPyramid, centerUV, lod).r;

            return closestZ > maxDepth;
        }
    }
    return false;
}

bool IsSphereOccludedAtlasPerspective(vec3 worldCenter, float radius, mat4 view, mat4 proj, float zNear, float zFar, vec4 atlasRect, sampler2D shadowDepthPyramid, float atlasSize, uint maxHizMipLevel, out float outScreenSizePixels) {
    vec3 viewCenter = (view * vec4(worldCenter, 1.0)).xyz;
    vec4 cascadeUVBounds;
    outScreenSizePixels = INFINITE_SCREEN_SIZE;

    if (ProjectSpherePerspective(viewCenter, radius, proj, zNear, cascadeUVBounds)) 
    {
        // Map local cascade UVs to global atlas UVs
        vec2 atlasUV_min = atlasRect.xy + cascadeUVBounds.xy * atlasRect.zw;
        vec2 atlasUV_max = atlasRect.xy + cascadeUVBounds.zw * atlasRect.zw;

        // Strict clamp to prevent bleeding into adjacent cascades during HZB sampling
        vec2 atlasLimitMin = atlasRect.xy;
        vec2 atlasLimitMax = atlasRect.xy + atlasRect.zw;
        atlasUV_min = clamp(atlasUV_min, atlasLimitMin, atlasLimitMax);
        atlasUV_max = clamp(atlasUV_max, atlasLimitMin, atlasLimitMax);

        vec2 sizeInPixels = (atlasUV_max - atlasUV_min) * atlasSize;
        outScreenSizePixels = max(sizeInPixels.x, sizeInPixels.y);

        // Sub-pixel culling
        if (outScreenSizePixels < 1.0) 
            return true;

        // Calculate HZB LOD (scaled to fit footprint into a 2x2 texel quad)
        float lod = max(0.0, ceil(log2(outScreenSizePixels * 0.5)));
        lod = clamp(lod, 0.0, float(maxHizMipLevel));
        vec2 centerUV = (atlasUV_min + atlasUV_max) * 0.5;
        float maxDepth = textureLod(shadowDepthPyramid, centerUV, lod).r;

        float sphereClosestDepth = -viewCenter.z - radius;
        float normalizedDepth = (sphereClosestDepth - zNear) / (zFar - zNear);

        return normalizedDepth > maxDepth;
    }
    return false;
}

bool IsSphereOccludedAtlasOrtho(vec3 worldCenter, float radius, mat4 viewProj, vec4 atlasRect, sampler2D shadowDepthPyramid, float atlasSize, uint maxHizMipLevel, out float outScreenSizePixels) {
    vec4 cascadeUVBounds;
    float closestZ;
    outScreenSizePixels = INFINITE_SCREEN_SIZE;

    if (ProjectSphereOrtho(worldCenter, radius, viewProj, cascadeUVBounds, closestZ)) 
    {
        // Map local cascade UVs to global atlas UVs
        vec2 atlasUV_min = atlasRect.xy + cascadeUVBounds.xy * atlasRect.zw;
        vec2 atlasUV_max = atlasRect.xy + cascadeUVBounds.zw * atlasRect.zw;

        // Strict clamp to prevent bleeding into adjacent cascades during HZB sampling
        vec2 atlasLimitMin = atlasRect.xy;
        vec2 atlasLimitMax = atlasRect.xy + atlasRect.zw;
        atlasUV_min = clamp(atlasUV_min, atlasLimitMin, atlasLimitMax);
        atlasUV_max = clamp(atlasUV_max, atlasLimitMin, atlasLimitMax);

        vec2 sizeInPixels = (atlasUV_max - atlasUV_min) * atlasSize;
        outScreenSizePixels = max(sizeInPixels.x, sizeInPixels.y);

        // Sub-pixel culling
        if (outScreenSizePixels < 1.0) 
            return true;

        // Calculate HZB LOD (scaled to fit footprint into a 2x2 texel quad)
        float lod = max(0.0, ceil(log2(outScreenSizePixels * 0.5)));
        lod = clamp(lod, 0.0, float(maxHizMipLevel));
        vec2 centerUV = (atlasUV_min + atlasUV_max) * 0.5;
        float maxDepth = textureLod(shadowDepthPyramid, centerUV, lod).r;

        return closestZ > maxDepth;
    }
    return false;
}


#endif