#version 460
#extension GL_GOOGLE_include_directive : require

// Editor ground grid: raycasts the world y = 0 plane per pixel, writes the hit
// depth so opaque scene geometry occludes the grid, and draws an anti-aliased
// minor/major lattice with coloured world X and Z axes. Drawn in the geometry
// scope after the sky and before transparents, alpha-blended over the sky.

#include "../../Includes/Core.glsl"
#include "../../Includes/Common/FrameGlobalContext.glsl"
#include "../../Includes/Common/Camera.glsl"
#include "../../Includes/PushConstants/PostPassPC.glsl"

layout(push_constant) uniform PushConstants {
    PostPassPC pc;
};

layout(location = 0) in vec2 outUV;
layout(location = 0) out vec4 outColor;

// Coverage of one lattice axis family: coordinate in cell units, distance to
// the nearest cell edge converted to pixels by fwidth keeps the line one pixel
// wide at any angle or distance.
float grid_line(vec2 coord, float width_px) {
    vec2 fw = max(fwidth(coord), vec2(1e-6));
    vec2 d = abs(fract(coord - 0.5) - 0.5) / fw;
    float l = min(d.x, d.y);
    return 1.0 - smoothstep(0.0, width_px, l);
}

float axis_line(float distance, float px_per_unit) {
    return 1.0 - smoothstep(0.0, 1.6, distance / max(px_per_unit, 1e-6));
}

void main() {
    FrameContextBuffer ctx = pc.frameGlobalContextBufferAddr;
    if (ctx.data.activeCameraEntity == INVALID_INDEX) discard;
    uint dense = GET_SPARSE_INDEX(ctx.data.cameraSparseMapBufferAddr, ctx.data.activeCameraEntity);
    if (dense == INVALID_INDEX) discard;
    CameraComponent cam = GET_CAMERA(ctx.data.cameraBufferAddr, dense);

    // Reconstruct the world ray through this pixel from the inverse
    // view-projection. Writing the matrix multiply this way matches the row
    // vector layout the host uses for viewProjVulkanInv and covers both the
    // perspective and orthographic editor cameras.
    vec2 ndc = outUV * 2.0 - 1.0;
    vec4 nearH = cam.viewProjVulkanInv * vec4(ndc, 0.0, 1.0);
    vec4 farH  = cam.viewProjVulkanInv * vec4(ndc, 1.0, 1.0);
    bool valid = abs(nearH.w) > 1e-6 && abs(farH.w) > 1e-6;
    vec3 p0 = valid ? nearH.xyz / nearH.w : vec3(0.0);
    vec3 p1 = valid ? farH.xyz / farH.w : vec3(0.0);
    vec3 rd = p1 - p0;
    float rd_len = length(rd);
    valid = valid && rd_len > 1e-6;
    if (valid) rd /= rd_len;

    float rd_y_safe = abs(rd.y) > 1e-5 ? rd.y : 1e-5;
    float plane_t = -p0.y / rd_y_safe;
    vec3 hit = p0 + rd * plane_t;

    vec4 clip = cam.viewProjVulkan * vec4(hit, 1.0);
    float w = clip.w;
    float depth = abs(w) > 1e-6 ? clip.z / w : -1.0;
    valid = valid && abs(rd.y) > 1e-5 && plane_t > 0.0 &&
            w > 1e-6 && depth > 0.0 && depth < 1.0;

    vec3 eye = cam.eye.xyz;
    float dist = length(hit - eye);

    // Lattice coverage. Minor cells are 1 m, major cells 10 m; each family
    // fades out with distance before its derivative footprint turns noisy.
    float min_fade = 1.0 - smoothstep(16.0, 46.0, dist);
    float maj_fade = 1.0 - smoothstep(90.0, 280.0, dist);
    float horizon_fade = smoothstep(0.004, 0.045, abs(rd.y));
    float fine = grid_line(hit.xz, 1.0) * min_fade;
    float major = grid_line(hit.xz / 10.0, 1.25) * maj_fade;
    float axis_x = axis_line(abs(hit.z), fwidth(hit.z)) * maj_fade; // world X (z = 0)
    float axis_z = axis_line(abs(hit.x), fwidth(hit.x)) * maj_fade; // world Z (x = 0)

    vec3 minor_col = vec3(0.50, 0.55, 0.62);
    vec3 major_col = vec3(0.78, 0.84, 0.94);
    vec3 axis_x_col = vec3(0.92, 0.26, 0.28);
    vec3 axis_z_col = vec3(0.26, 0.52, 0.96);

    // Premultiplied composition: the pipeline blends ONE / ONE_MINUS_SRC_ALPHA.
    vec3 premult = minor_col * (fine * 0.30);
    float alpha = fine * 0.30;

    float a = major * 0.66;
    premult = premult * (1.0 - a) + major_col * a;
    alpha = alpha * (1.0 - a) + a;

    a = axis_x * 0.88;
    premult = premult * (1.0 - a) + axis_x_col * a;
    alpha = alpha * (1.0 - a) + a;

    a = axis_z * 0.88;
    premult = premult * (1.0 - a) + axis_z_col * a;
    alpha = alpha * (1.0 - a) + a;

    premult *= horizon_fade;
    alpha *= horizon_fade;

    if (!valid || !(alpha > 0.002)) discard;
    gl_FragDepth = clamp(depth, 0.0, 1.0);
    outColor = vec4(premult, alpha);
}
