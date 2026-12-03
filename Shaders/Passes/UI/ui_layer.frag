#version 460

// BF_GPU UI layer composite fragment shader.
//
// The retained layer already holds premultiplied colour, so this is a plain
// sample; the pipeline blends it with ONE / ONE_MINUS_SRC_ALPHA, which is the
// same state the direct overlay draw uses.

layout(set = 0, binding = 0) uniform sampler2D layer;

layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 frag_colour;

void main() {
    frag_colour = texture(layer, uv);
}
