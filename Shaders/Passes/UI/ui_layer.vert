#version 460

// BF_GPU UI layer blit vertex shader.
//
// One fullscreen triangle; the retained UI layer is a texture, so no vertex
// buffer is bound. Vulkan's NDC origin is top-left, which matches the layer's
// top-left pixel space, so the generated uv needs no flip.

layout(location = 0) out vec2 uv;

void main() {
    vec2 p = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2);
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
    uv = p;
}
