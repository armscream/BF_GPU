#version 460

// Preview viewport flat-shaded fragment shader. No textures: a simple sun +
// ambient term keeps the preview readable and independent of the scene's
// materials or lighting state.

layout(location = 0) in vec3 inNormal;
layout(location = 0) out vec4 outColour;

void main() {
    vec3 n = normalize(inNormal);
    if (!gl_FrontFacing) n = -n;
    float ndl = max(dot(n, normalize(vec3(0.45, 0.78, 0.42))), 0.0);
    float fill = max(dot(n, normalize(vec3(-0.5, 0.2, -0.7))), 0.0) * 0.18;
    vec3 base = vec3(0.72, 0.76, 0.82);
    vec3 colour = base * (0.26 + 0.74 * ndl + fill);
    outColour = vec4(colour, 1.0);
}
