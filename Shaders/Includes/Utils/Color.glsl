#ifndef BF_GPU_UTILS_COLOR_GLSL
#define BF_GPU_UTILS_COLOR_GLSL

// Shared environment sampling and tonemapping helpers. Used by the shading
// pass, the sky background and the post chain so all three agree on what
// "linear" and "exposed" mean.

#include "../Core.glsl"
#include "../Common/FrameGlobalContext.glsl"

// Top mip of the 256² x6 environment cube (9 levels).
#define BF_ENV_MAX_LOD 8.0

// Cheap procedural sky used when no environment cube is bound.
vec3 bf_env_fallback(vec3 dir) {
    float t = clamp(dir.y, -1.0, 1.0);
    vec3 zenith  = vec3(0.30, 0.42, 0.66);
    vec3 horizon = vec3(0.98, 0.94, 0.90);
    vec3 ground  = vec3(0.16, 0.14, 0.13);
    if (t >= 0.0) return mix(horizon, zenith, pow(t, 0.55));
    return mix(horizon, ground, pow(-t, 0.45));
}

// Sample the environment cube bound as a static combined sampler (set 2). The
// procedural fallback keeps early frames (no environment baked yet) shaded.
vec3 bf_env_cube(samplerCube envCube, uint envIdx, vec3 dir, float lod) {
    if (envIdx == INVALID_INDEX) return bf_env_fallback(dir);
    return textureLod(envCube, dir, lod).rgb;
}

vec3 bf_aces(vec3 x) {
    // Keep the rational fit finite: inf inputs produce inf/inf = NaN and black
    // spots on HDR sun/moon discs.
    x = clamp(x, vec3(0.0), vec3(60000.0));
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

#endif
