// BF_GPU/Terrain_Splat.odin
//
// Terrain splat layer: a greyscale layer-id map over the active terrain
// footprint. It is editor-only authoring data shipped through the renderer
// service; the shaders sample it for the Splat Map material node and the
// Splatmap overlay view. Like the micro-decal layer it is a flat storage buffer
// published through Terrain_Root, so the terrain pipeline needs no descriptor
// set changes.
package BF_GPU

import "core:sync"
import vma "../../dependencies/odin-vma"
import vk "vendor:vulkan"

TERRAIN_SPLAT_MAX_RES :: u32(4096)
TERRAIN_SPLAT_MAX_TEXELS :: TERRAIN_SPLAT_MAX_RES * TERRAIN_SPLAT_MAX_RES
TERRAIN_SPLAT_BUFFER_BYTES :: vk.DeviceSize(size_of(u8) * TERRAIN_SPLAT_MAX_TEXELS)

@(private)
Terrain_Splat_Layer :: struct {
	lock:         sync.Mutex,
	origin:       [2]f32,
	span:         f32,
	width:        u32,
	height:       u32,
	active_layer: u32,
	layer_count:  u32,
	texels:       []u8,
	revision:     u64,
}

@(private)
TERRAIN_SPLAT: Terrain_Splat_Layer

// terrain_splat_set publishes the active region's layer-id map. `texels` is
// width * height bytes; the data is copied so the caller retains ownership.
terrain_splat_set :: proc(
	origin_x, origin_z, span: f32,
	width, height: u32,
	texels: [^]u8,
	texel_count: u32,
	active_layer, layer_count: u32,
) -> bool {
	if !(span > 0) || width == 0 || height == 0 do return false
	if width > TERRAIN_SPLAT_MAX_RES || height > TERRAIN_SPLAT_MAX_RES do return false
	if texels == nil || texel_count != width * height do return false

	sync.mutex_lock(&TERRAIN_SPLAT.lock)
	defer sync.mutex_unlock(&TERRAIN_SPLAT.lock)
	count := int(texel_count)
	if len(TERRAIN_SPLAT.texels) != count {
		delete(TERRAIN_SPLAT.texels, context.allocator)
		TERRAIN_SPLAT.texels = make([]u8, count, context.allocator)
	}
	copy(TERRAIN_SPLAT.texels, texels[:count])
	TERRAIN_SPLAT.origin = {origin_x, origin_z}
	TERRAIN_SPLAT.span = span
	TERRAIN_SPLAT.width = width
	TERRAIN_SPLAT.height = height
	TERRAIN_SPLAT.active_layer = active_layer
	TERRAIN_SPLAT.layer_count = layer_count
	TERRAIN_SPLAT.revision += 1
	return true
}

terrain_splat_clear :: proc() {
	sync.mutex_lock(&TERRAIN_SPLAT.lock)
	defer sync.mutex_unlock(&TERRAIN_SPLAT.lock)
	delete(TERRAIN_SPLAT.texels, context.allocator)
	TERRAIN_SPLAT.texels = nil
	TERRAIN_SPLAT.width = 0
	TERRAIN_SPLAT.height = 0
	TERRAIN_SPLAT.active_layer = 0
	TERRAIN_SPLAT.layer_count = 0
	TERRAIN_SPLAT.span = 0
	TERRAIN_SPLAT.origin = {}
	TERRAIN_SPLAT.revision += 1
}

// terrain_splat_upload_slot writes this frame slot's splat buffer and publishes
// the layer through the terrain root. The render thread calls it while it holds
// instance 0's lock (mesh -> decals -> splat lock order).
@(private)
terrain_splat_upload_slot :: proc(slot: int, root: ^Terrain_Root) {
	st := &DEBUG_STATE
	sync.mutex_lock(&TERRAIN_SPLAT.lock)
	defer sync.mutex_unlock(&TERRAIN_SPLAT.lock)

	if TERRAIN_SPLAT.texels == nil || TERRAIN_SPLAT.width == 0 ||
	   st.terrain_splat_buffers[slot].allocation == nil ||
	   st.terrain_splat_mapped[slot] == nil {
		root.splat = 0
		root.splat_info = {0, 0, 0, 0}
		root.splat_params = {0, 0, 0, 0}
		return
	}

	root.splat = u64(st.terrain_splat_buffers[slot].device_address)
	root.splat_info = {
		TERRAIN_SPLAT.origin.x,
		TERRAIN_SPLAT.origin.y,
		f32(TERRAIN_SPLAT.width),
		f32(TERRAIN_SPLAT.height),
	}
	root.splat_params = {
		TERRAIN_SPLAT.span,
		f32(TERRAIN_SPLAT.active_layer),
		f32(TERRAIN_SPLAT.layer_count),
		0,
	}
	if st.terrain_slot_splat_revision[slot] == TERRAIN_SPLAT.revision do return

	dst := cast([^]u8)st.terrain_splat_mapped[slot]
	copy(dst[:len(TERRAIN_SPLAT.texels)], TERRAIN_SPLAT.texels)
	st.terrain_slot_splat_revision[slot] = TERRAIN_SPLAT.revision
	_ = vma.FlushAllocation(
		BF_GPU_STATE.vulkan.allocator,
		st.terrain_splat_buffers[slot].allocation,
		0,
		vk.DeviceSize(len(TERRAIN_SPLAT.texels)),
	)
}
