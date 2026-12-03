#version 460

// BF_GPU UI overlay vertex shader.
//
// Attribute layout matches Core.UI_Draw_Vertex / CalcUI's Packed_Vertex:
//   location 0 : vec2  position
//   location 1 : vec2  uv          (u16 normalized)
//   location 2 : vec4  colour      (u8 normalized)
//   location 3 : vec4  shape       (kind, softness/blur, half width, half height)
//   location 4 : vec2  local
//   location 5 : vec4  corners     (u16 normalized, 1/16 px fixed point)
//   location 6 : vec4  border      (i16 normalized, signed)
//   location 7 : float opacity
//
// The viewport is a push constant so the pass needs no uniform buffer.

layout(push_constant) uniform PC {
    vec2 viewport;
    //* Length of the backdrop mip chain; zero disables the glass blur.
    float backdrop_mips;
    float pad;
} pc;

layout(location=0) in vec2 position;
layout(location=1) in vec2 tex_coord;
layout(location=2) in vec4 colour;
layout(location=3) in vec4 shape;
layout(location=4) in vec2 local;
layout(location=5) in vec4 corners;
layout(location=6) in vec4 border;
layout(location=7) in float opacity;

layout(location=0) out vec2 uv;
layout(location=1) out vec4 v_colour;
layout(location=2) out vec4 v_shape;
layout(location=3) out vec2 v_local;
layout(location=4) out vec4 v_corners;
layout(location=5) out vec4 v_border;
layout(location=6) out float v_opacity;

void main() {
    //* Vulkan's framebuffer origin is top-left and NDC y runs down, so the
    //* CalcUI top-left pixel space maps directly without the SDL-GPU flip.
    vec2 ndc = vec2(
        position.x / pc.viewport.x * 2.0 - 1.0,
        position.y / pc.viewport.y * 2.0 - 1.0
    );
    gl_Position = vec4(ndc, 0.0, 1.0);
    uv = tex_coord;
    v_colour = colour;
    v_shape = shape;
    v_local = local;
    v_corners = corners * 4095.9375;
    v_border = border * 256.0;
    v_opacity = opacity;
}
