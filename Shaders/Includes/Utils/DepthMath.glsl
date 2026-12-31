#ifndef BF_GPU_INCLUDES_UTILS_DEPTH_MATH_GLSL
#define BF_GPU_INCLUDES_UTILS_DEPTH_MATH_GLSL

#include "../Common/Camera.glsl"

// Converts non-linear hardware depth to linear view-space depth
float ConvertDepthToLinear(float depth, float nearPlane, float farPlane) {
    return (nearPlane * farPlane) / (farPlane - depth * (farPlane - nearPlane));
}

// Perspective projections store -1 in the w-from-z matrix element; orthographic
// projections leave it 0 and write linear NDC depth.
bool IsPerspectiveProjection(mat4 projVulkan) {
    return abs(projVulkan[2][3]) > 0.5;
}

// Converts hardware depth to linear view depth for the active camera.
float ConvertDepthToLinearCamera(float depth, CameraComponent cam) {
    if (!IsPerspectiveProjection(cam.projVulkan)) {
        return mix(cam.params.x, cam.params.y, depth);
    }
    return ConvertDepthToLinear(depth, cam.params.x, cam.params.y);
}

// Converts non-linear hardware depth to a 0..1 normalized linear depth
float ConvertDepthToLinearNormalized(float depth, float nearPlane, float farPlane) {
    float linear = ConvertDepthToLinear(depth, nearPlane, farPlane);
    return (linear - nearPlane) / (farPlane - nearPlane);
}

// Converts a 0..1 normalized linear depth back to non-linear hardware depth
float ConvertLinearNormalizedToDepth(float linearNormalized, float nearPlane, float farPlane) {
    float linear = mix(nearPlane, farPlane, linearNormalized);
    return (farPlane - (nearPlane * farPlane) / linear) / (farPlane - nearPlane);
}

// Reconstructs the 3D world-space position from 2D UV coordinates and hardware depth
vec3 ReconstructWorldPosition(vec2 uv, float depth, mat4 viewProjInv) {
    vec4 ndc = vec4(uv * 2.0 - 1.0, depth, 1.0);
    vec4 worldPos = viewProjInv * ndc;
    return worldPos.xyz / worldPos.w;
}

// Reconstructs the 3D view-space position from 2D UV coordinates and hardware depth
vec3 ReconstructViewPosition(vec2 uv, float depth, mat4 projInv) {
    vec4 ndc = vec4(uv * 2.0 - 1.0, depth, 1.0);
    vec4 viewPos = projInv * ndc;
    return viewPos.xyz / viewPos.w;
}

vec3 GetViewPosFromLinearZ(vec2 uv, float linearZ, CameraComponent camera) {
    float hwDepth = ConvertLinearNormalizedToDepth(linearZ, camera.params.x, camera.params.y);
    vec3 worldPos = ReconstructWorldPosition(uv, hwDepth, camera.viewProjVulkanInv);
    return (camera.view * vec4(worldPos, 1.0)).xyz;
}

#endif