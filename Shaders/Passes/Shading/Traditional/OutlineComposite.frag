#version 460

layout(location = 0) out vec4 outColor;

// Flat selection colour. The stencil test upstream keeps this to the ring.

void main() {
    outColor = vec4(1.0, 0.55, 0.12, 1.0);
}
