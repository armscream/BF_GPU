#version 460
#extension GL_GOOGLE_include_directive : require

// Radial billboard sprite. The output is premultiplied: the additive pipeline
// blends ONE/ONE and the alpha pipeline ONE/ONE_MINUS_SRC_ALPHA.

#include "../../Includes/Core.glsl"

layout(location = 0) in vec2 inUV;
layout(location = 1) in vec4 inColour;
layout(location = 0) out vec4 outColor;

void main() {
    vec2 centred = inUV * 2.0 - 1.0;
    float radial = clamp(1.0 - dot(centred, centred), 0.0, 1.0);
    float alpha = radial * radial * inColour.a;
    outColor = vec4(inColour.rgb * alpha, alpha);
}
