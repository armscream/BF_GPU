// BF_GPU/Cloud_Shadow.odin
//
// Baked cloud-shadow transmittance grid. A 512x512 world-space buffer (16 m
// texels over an 8 km camera-centred window) and a 256x256 near 2 km window
// are rewritten by Shaders/Passes/Atmosphere/CloudShadow.comp while the
// procedural cloud deck is active, so drifting clouds cast moving shadows while
// receivers pay one bilinear buffer fetch instead of evaluating the cloud fbm
// per fragment. Origins are latched to the bake frame and the bake cadence is
// split (far every 8th frame, near every 4th) so frames between bakes never mix
// a new camera origin with an old grid and the far bake costs half as much.

package BF_GPU

import "core:math"
import vk "vendor:vulkan"

CLOUD_SHADOW_SIZE :: u32(512)
CLOUD_SHADOW_EXTENT :: f32(8192.0)
// Near window: fine gap detail around the camera (8 m texels).
CLOUD_SHADOW_NEAR_SIZE :: u32(256)
CLOUD_SHADOW_NEAR_EXTENT :: f32(2048.0)
CLOUD_SHADOW_BAKE_INTERVAL :: u32(4)
CLOUD_SHADOW_NEAR_BAKE_OFFSET :: u32(2)
CLOUD_SHADOW_FAR_BAKE_INTERVAL :: u32(8)

@(private)
Cloud_Shadow_State :: struct {
	buffer:        Vulkan_Buffer,
	addr:          u64,
	near_buffer:   Vulkan_Buffer,
	near_addr:     u64,
	initialized:   bool,
	far_baked:     bool,
	near_baked:    bool,
	far_origin_x:  f32,
	far_origin_z:  f32,
	near_origin_x: f32,
	near_origin_z: f32,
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
	vulkan_diag_set_object_name(u64(buf.buffer), .BUFFER, "CloudShadow.Buffer")
	st.buffer = buf
	st.addr = u64(buf.device_address)
	near_size := vk.DeviceSize(CLOUD_SHADOW_NEAR_SIZE) * vk.DeviceSize(CLOUD_SHADOW_NEAR_SIZE) * vk.DeviceSize(size_of(f32))
	if near, near_ok := vulkan_create_buffer(near_size, {.STORAGE_BUFFER, .SHADER_DEVICE_ADDRESS}, .GPU_ONLY); near_ok {
		vulkan_diag_set_object_name(u64(near.buffer), .BUFFER, "CloudShadow.NearBuffer")
		st.near_buffer = near
		st.near_addr = u64(near.device_address)
	}
	st.far_baked = false
	st.near_baked = false
	st.far_origin_x = 0
	st.far_origin_z = 0
	st.near_origin_x = 0
	st.near_origin_z = 0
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

// Bake cadence queries shared with Atmosphere.odin.
cloud_shadow_far_bake_due :: proc(frame_idx: u64) -> bool {
	st := &CLOUD_SHADOW_STATE
	return !st.far_baked || (frame_idx % u64(CLOUD_SHADOW_FAR_BAKE_INTERVAL)) == 0
}

cloud_shadow_near_bake_due :: proc(frame_idx: u64) -> bool {
	st := &CLOUD_SHADOW_STATE
	return !st.near_baked ||
		(frame_idx % u64(CLOUD_SHADOW_BAKE_INTERVAL)) == u64(CLOUD_SHADOW_NEAR_BAKE_OFFSET)
}

cloud_shadow_mark_baked :: proc(near: bool) {
	st := &CLOUD_SHADOW_STATE
	if near {
		st.near_baked = true
	} else {
		st.far_baked = true
	}
}

// Publishes the baked grid address and the latched world window to the frame
// context. Sampling falls back to unshadowed whenever valid is 0 (before the
// first bake or when the procedural cloud deck is inactive).
cloud_shadow_sync :: proc(
	fc: ^Gpu_Frame_Global_Context,
	eye: [3]f32,
	have_eye: bool,
	frame_idx: u64,
) {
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
	if (fc.sky_flags & 4) == 0 {
		// Procedural deck inactive: force a fresh bake when it returns.
		st.far_baked = false
		st.near_baked = false
	}
	center_x := eye[0] if have_eye else 0.0
	center_z := eye[2] if have_eye else 0.0

	// Origins update only on a bake frame, so frames between bakes sample the
	// exact window the stored grid was baked for.
	if cloud_shadow_far_bake_due(frame_idx) {
		texel := CLOUD_SHADOW_EXTENT / f32(CLOUD_SHADOW_SIZE)
		st.far_origin_x = math.floor_f32((center_x - CLOUD_SHADOW_EXTENT * 0.5) / texel) * texel
		st.far_origin_z = math.floor_f32((center_z - CLOUD_SHADOW_EXTENT * 0.5) / texel) * texel
	}
	if cloud_shadow_near_bake_due(frame_idx) {
		near_texel := CLOUD_SHADOW_NEAR_EXTENT / f32(CLOUD_SHADOW_NEAR_SIZE)
		st.near_origin_x = math.floor_f32((center_x - CLOUD_SHADOW_NEAR_EXTENT * 0.5) / near_texel) * near_texel
		st.near_origin_z = math.floor_f32((center_z - CLOUD_SHADOW_NEAR_EXTENT * 0.5) / near_texel) * near_texel
	}

	fc.cloud_shadow_buffer_addr = st.addr
	fc.cloud_shadow_origin_x = st.far_origin_x
	fc.cloud_shadow_origin_z = st.far_origin_z
	fc.cloud_shadow_extent = CLOUD_SHADOW_EXTENT
	fc.cloud_shadow_size = CLOUD_SHADOW_SIZE
	fc.cloud_shadow_valid = st.addr != 0 && st.far_baked ? 1 : 0

	fc.cloud_shadow_near_buffer_addr = st.near_addr
	fc.cloud_shadow_near_origin_x = st.near_origin_x
	fc.cloud_shadow_near_origin_z = st.near_origin_z
	fc.cloud_shadow_near_extent = CLOUD_SHADOW_NEAR_EXTENT
	fc.cloud_shadow_near_size = CLOUD_SHADOW_NEAR_SIZE
	fc.cloud_shadow_near_valid = st.near_addr != 0 && st.near_baked ? 1 : 0
}
