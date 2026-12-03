#version 460

// Fullscreen triangle for the selection-outline composite. The stencil test
// discards every fragment outside the ring, so this covers the whole viewport
// and lets the pipeline's stencil compare keep only the outline pixels.

void main() {
    vec2 p = vec2(float((gl_VertexIndex << 1) & 2), float(gl_VertexIndex & 2));
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
