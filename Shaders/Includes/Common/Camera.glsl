#ifndef BF_GPU_INCLUDES_COMMON_CAMERA_GLSL
#define BF_GPU_INCLUDES_COMMON_CAMERA_GLSL

struct CameraComponent {
    mat4 view;
    mat4 viewInv;
    mat4 projVulkan;
    mat4 projVulkanInv;
    mat4 viewProjVulkan;
    mat4 viewProjVulkanInv;
    vec4 eye;
    vec4 params; // (near, far, padding, padding)
    vec4 frustum[6];
};

layout(buffer_reference, std430) readonly restrict buffer CameraPool { 
    CameraComponent data[]; 
};

// Culling only needs the view/projection, eye, clip planes and frustum planes.
// Loading this half-size view avoids copying the full 512-byte CameraComponent
// (including its inverse matrices) in every culling invocation.
struct CullCamera {
    mat4 view;
    mat4 projVulkan;
    vec4 eye;
    vec4 params;
    vec4 frustum[6];
};

CullCamera LoadCullCamera(CameraPool pool, uint idx) {
    CullCamera cam;
    cam.view = pool.data[idx].view;
    cam.projVulkan = pool.data[idx].projVulkan;
    cam.eye = pool.data[idx].eye;
    cam.params = pool.data[idx].params;
    for (int i = 0; i < 6; ++i) cam.frustum[i] = pool.data[idx].frustum[i];
    return cam;
}

#define GET_CAMERA_POOL(addr)   (addr)
#define GET_CAMERA(addr, idx)   (addr).data[idx]

#define GET_CAMERA_NEAR(cam)    ((cam).params.x)
#define GET_CAMERA_FAR(cam)     ((cam).params.y)

#endif