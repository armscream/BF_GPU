#ifndef BF_GPU_INCLUDES_COMMON_SUN_CONTACT_GLSL
#define BF_GPU_INCLUDES_COMMON_SUN_CONTACT_GLSL

#include "../Core.glsl"

// Per-pass static binding 6: filtered screen-space sun contact visibility,
// produced by SunContact.frag/SunContactFilter.frag before opaque shading.
layout(set = 2, binding = 6) uniform sampler2D bfSunContactShadow;

// Traditional shading flag bit; must match TR_SHADING_SUN_CONTACT_SHADOWS in
// Gpu_Types.odin.
const uint BF_SHADING_SUN_CONTACT_SHADOWS = 8u;

// Returns the contact-shadow visibility factor (1 = no extra occlusion). The
// per-frame flag keeps the texture fetch out of the shader entirely when the
// feature is off. Transparent materials are not in the depth prepass the map
// was built from, so they keep the shadow-map term alone.
float bf_sun_contact_shadow(uint shadingFlags, uint materialRenderType) {
    if ((shadingFlags & BF_SHADING_SUN_CONTACT_SHADOWS) == 0u) {
        return 1.0;
    }
    if (materialRenderType == 2u) {
        return 1.0;
    }
    vec2 size = vec2(textureSize(bfSunContactShadow, 0));
    vec2 uv = gl_FragCoord.xy / max(size, vec2(1.0));
    return clamp(textureLod(bfSunContactShadow, uv, 0.0).r, 0.0, 1.0);
}

#endif
