// BF_GPU/Cloud_Shadow.odin
//
// Baked cloud-shadow transmittance grid. A 512x512 world-space buffer (16 m
// texels over an 8 km camera-centred window) is rewritten by
// Shaders/Passes/Atmosphere/CloudShadow.comp every frame the procedural cloud
// deck is active, so drifting clouds cast moving shadows while receivers pay
// one bilinear buffer fetch instead of evaluating the cloud fbm per fragment.
// The window snaps to texel boundaries as the camera moves, so baking never
// makes the shadow pattern swim.

package BF_GPU

import "core:math"
import vk "vendor:vulkan"

CLOUD_SHADOW_SIZE :: u32(512)
CLOUD_SHADOW_EXTENT :: f32(8192.0)
// Near window: fine gap detail around the camera (8 m texels).
CLOUD_SHADOW_NEAR_SIZE :: u32(256)
CLOUD_SHADOW_NEAR_EXTENT :: f32(2048.0)

@(private)
Cloud_Shadow_State :: struct {
	buffer:      Vulkan_Buffer,
	addr:        u64,
	near_buffer: Vulkan_Buffer,
	near_addr:   u64,
	initialized: bool,
}

@(private)
CLOUD_SHADOW_STATE: Cloud_Shadow_State

@(private)
cloud_shadow_init :: proc() -> bool {
	st := &CLOUD_SHADOW_STATE
	if st.initialized do return true
	if BF_GPU_STATE.vulkan.device == nil || BF_GPU_STATE.vulkan.allocator == nil do return false
	size := vk.DeviceSize(CLOUD_SHADOW_SIZE) * vk.DeviceSize(CLOUD_SHADOW_SIZE) * vk.DeviceSize(size_of(f32))
	buf, ok := vulkan_create_buffer(size, {.STORAGE_BUFFER, .SHADER_DEVICE_ADDRESS}, .GPU_ONLY)
	if !ok do return false
	st.buffer = buf
	st.addr = u64(buf.device_address)
	near_size := vk.DeviceSize(CLOUD_SHADOW_NEAR_SIZE) * vk.DeviceSize(CLOUD_SHADOW_NEAR_SIZE) * vk.DeviceSize(size_of(f32))
	if near, near_ok := vulkan_create_buffer(near_size, {.STORAGE_BUFFER, .SHADER_DEVICE_ADDRESS}, .GPU_ONLY); near_ok {
		st.near_buffer = near
		st.near_addr = u64(near.device_address)
	}
	st.initialized = true
	return true
}

vulkan_cloud_shadow_shutdown :: proc() {
	st := &CLOUD_SHADOW_STATE
	if st.initialized && st.buffer.allocation != nil {
		vulkan_destroy_buffer_now(&st.buffer)
	}
	if st.initialized && st.near_buffer.allocation != nil {
		vulkan_destroy_buffer_now(&st.near_buffer)
	}
	st^ = {}
}

// Publishes the baked grid address and world window to the frame context.
// Sampling falls back to the analytic cloud visibility whenever valid is 0.
cloud_shadow_sync :: proc(fc: ^Gpu_Frame_Global_Context, eye: [3]f32, have_eye: bool) {
	fc.cloud_shadow_buffer_addr = 0
	fc.cloud_shadow_origin_x = 0
	fc.cloud_shadow_origin_z = 0
	fc.cloud_shadow_extent = CLOUD_SHADOW_EXTENT
	fc.cloud_shadow_size = 0
	fc.cloud_shadow_valid = 0
	fc.cloud_shadow_near_buffer_addr = 0
	fc.cloud_shadow_near_origin_x = 0
	fc.cloud_shadow_near_origin_z = 0
	fc.cloud_shadow_near_extent = CLOUD_SHADOW_NEAR_EXTENT
	fc.cloud_shadow_near_size = 0
	fc.cloud_shadow_near_valid = 0
	if !cloud_shadow_init() do return
	st := &CLOUD_SHADOW_STATE
	center_x := eye[0] if have_eye else 0.0
	center_z := eye[2] if have_eye else 0.0

	texel := CLOUD_SHADOW_EXTENT / f32(CLOUD_SHADOW_SIZE)
	origin_x := math.floor_f32((center_x - CLOUD_SHADOW_EXTENT * 0.5) / texel) * texel
	origin_z := math.floor_f32((center_z - CLOUD_SHADOW_EXTENT * 0.5) / texel) * texel
	fc.cloud_shadow_buffer_addr = st.addr
	fc.cloud_shadow_origin_x = origin_x
	fc.cloud_shadow_origin_z = origin_z
	fc.cloud_shadow_extent = CLOUD_SHADOW_EXTENT
	fc.cloud_shadow_size = CLOUD_SHADOW_SIZE
	fc.cloud_shadow_valid = st.addr != 0 ? 1 : 0

	near_texel := CLOUD_SHADOW_NEAR_EXTENT / f32(CLOUD_SHADOW_NEAR_SIZE)
	near_origin_x := math.floor_f32((center_x - CLOUD_SHADOW_NEAR_EXTENT * 0.5) / near_texel) * near_texel
	near_origin_z := math.floor_f32((center_z - CLOUD_SHADOW_NEAR_EXTENT * 0.5) / near_texel) * near_texel
	fc.cloud_shadow_near_buffer_addr = st.near_addr
	fc.cloud_shadow_near_origin_x = near_origin_x
	fc.cloud_shadow_near_origin_z = near_origin_z
	fc.cloud_shadow_near_extent = CLOUD_SHADOW_NEAR_EXTENT
	fc.cloud_shadow_near_size = CLOUD_SHADOW_NEAR_SIZE
	fc.cloud_shadow_near_valid = st.near_addr != 0 ? 1 : 0
}
