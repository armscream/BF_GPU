#version 460

// Fullscreen triangle for the post chain. No vertex buffer: gl_VertexIndex
// expands to (-1,-1) (3,-1) (-1,3) and outUV covers 0..2, so the visible
// [0,1] range maps exactly onto the render area.
//
// z is the far plane so the sky, which is the only pass that binds a depth
// buffer, is rejected wherever opaque geometry already wrote nearer depth.
layout(location = 0) out vec2 outUV;

void main() {
    vec2 p = vec2(float((gl_VertexIndex << 1) & 2), float(gl_VertexIndex & 2));
    outUV = p;
    gl_Position = vec4(p * 2.0 - 1.0, 1.0, 1.0);
}
