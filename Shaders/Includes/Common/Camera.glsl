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

// Dense camera indices come from the sparse map and are INVALID_INDEX when
// the frame has no active/cull camera (map load, hidden viewport). Indexing
// CameraPool at 0xFFFFFFFF faults the GPU, so unresolved indices alias slot 0
// (allocated even when empty) instead.
uint SafeCameraIndex(uint idx) {
    return idx == 0xFFFFFFFFu ? 0u : idx;
}

CullCamera LoadCullCamera(CameraPool pool, uint idx) {
    CullCamera cam;
    uint i = SafeCameraIndex(idx);
    cam.view = pool.data[i].view;
    cam.projVulkan = pool.data[i].projVulkan;
    cam.eye = pool.data[i].eye;
    cam.params = pool.data[i].params;
    for (int f = 0; f < 6; ++f) cam.frustum[f] = pool.data[i].frustum[f];
    return cam;
}

#define GET_CAMERA_POOL(addr)   (addr)
#define GET_CAMERA(addr, idx)   (addr).data[SafeCameraIndex(idx)]

#define GET_CAMERA_NEAR(cam)    ((cam).params.x)
#define GET_CAMERA_FAR(cam)     ((cam).params.y)

#endif