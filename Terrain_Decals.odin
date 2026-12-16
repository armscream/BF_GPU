// BF_GPU/Terrain_Decals.odin
//
// Micro-decal normal-depth layer. Footprints, tyre tracks and similar marks do
// not touch the height field: they live in a world-space RGBA8 layer whose
// channels are tangent normal X/Z (8-bit biased), a visual depth/occlusion term
// and coverage. The terrain fragment samples it and perturbs the shading normal
// only, so collision and geometry stay exactly the authored surface.
//
// The layer is a flat storage buffer exposed through Terrain_Root, so the terrain
// pipeline needs no descriptor set. It covers the authored terrain footprint at a
// fixed resolution derived from the cell count.
package BF_GPU

import "core:math"
import "core:sync"
import vma "../../dependencies/odin-vma"
import vk "vendor:vulkan"

// A footprint is far below a terrain cell, so the layer runs at a multiple of the
// cell count and caps to bound memory. 512^2 RGBA8 = 1 MiB per frame slot.
TERRAIN_DECAL_MAX_RES :: u32(512)
TERRAIN_DECAL_MIN_RES :: u32(16)
TERRAIN_DECAL_MAX_TEXELS :: TERRAIN_DECAL_MAX_RES * TERRAIN_DECAL_MAX_RES
TERRAIN_DECAL_BUFFER_BYTES :: vk.DeviceSize(size_of(u32) * TERRAIN_DECAL_MAX_TEXELS)

// Terrain_Decal_Sample is the decoded CPU view of one texel (used by tests and
// the editor readout).
Terrain_Decal_Sample :: struct {
	normal:   [2]f32, // world XZ tangent-space normal perturbation
	depth:    f32, // 0..1 visual occlusion/depth weight
	coverage: f32, // 0..1
}

@(private)
Terrain_Decal_Layer :: struct {
	lock:       sync.Mutex,
	origin:     [2]f32, // world XZ of the layer's (0,0) corner
	span:       f32, // world size covered by one axis
	resolution: u32,
	texels:     []u32,
	revision:   u64,
}

@(private)
TERRAIN_DECALS: Terrain_Decal_Layer

// terrain_decals_configure resizes the layer to cover `span` metres starting at
// `origin`. Unchanged bounds are a no-op so a sculpt revision does not wipe the
// decals. A bounds change clears the layer (the texel frame moved).
terrain_decals_configure :: proc(
	origin_x, origin_z, span: f32,
	resolution: u32,
) -> bool {
	if !(span > 0) do return false
	res := clamp(resolution, TERRAIN_DECAL_MIN_RES, TERRAIN_DECAL_MAX_RES)

	sync.mutex_lock(&TERRAIN_DECALS.lock)
	defer sync.mutex_unlock(&TERRAIN_DECALS.lock)
	if TERRAIN_DECALS.texels != nil &&
	   TERRAIN_DECALS.origin.x == origin_x && TERRAIN_DECALS.origin.y == origin_z &&
	   TERRAIN_DECALS.span == span && TERRAIN_DECALS.resolution == res {
		return true
	}

	delete(TERRAIN_DECALS.texels, context.allocator)
	n := int(res) * int(res)
	TERRAIN_DECALS.texels = make([]u32, n, context.allocator)
	TERRAIN_DECALS.origin = {origin_x, origin_z}
	TERRAIN_DECALS.span = span
	TERRAIN_DECALS.resolution = res
	TERRAIN_DECALS.revision += 1
	return true
}

// terrain_decals_clear drops the layer and its GPU upload revision.
terrain_decals_clear :: proc() {
	sync.mutex_lock(&TERRAIN_DECALS.lock)
	defer sync.mutex_unlock(&TERRAIN_DECALS.lock)
	delete(TERRAIN_DECALS.texels, context.allocator)
	TERRAIN_DECALS.texels = nil
	TERRAIN_DECALS.resolution = 0
	TERRAIN_DECALS.span = 0
	TERRAIN_DECALS.origin = {}
	TERRAIN_DECALS.revision += 1
}

// terrain_decal_stamp blends one elliptical footprint into the layer. `normal_x`
// / `normal_z` is the world-XZ shading normal perturbation (for example the
// direction a tread pushes the surface); `depth` is a 0..1 visual occlusion term;
// `strength` is the 0..1 coverage weight. It never touches the height field.
terrain_decal_stamp :: proc(
	world_x, world_z, radius: f32,
	normal_x, normal_z, depth, strength: f32,
) -> bool {
	return terrain_decal_stamp_shaped(world_x, world_z, radius, normal_x, normal_z, depth, strength, 0)
}

// terrain_decal_stamp_shaped blends one elliptical footprint with a 0..1
// shoulder: 0 keeps the fixed smooth falloff, values toward 1 flatten the core
// and tighten the edge transition.
terrain_decal_stamp_shaped :: proc(
	world_x, world_z, radius: f32,
	normal_x, normal_z, depth, strength, shoulder: f32,
) -> bool {
	if !(radius > 0) || !(strength > 0) do return false

	sync.mutex_lock(&TERRAIN_DECALS.lock)
	defer sync.mutex_unlock(&TERRAIN_DECALS.lock)
	res := int(TERRAIN_DECALS.resolution)
	if res == 0 || TERRAIN_DECALS.texels == nil do return false
	span := TERRAIN_DECALS.span
	if !(span > 0) do return false

	px := (world_x - TERRAIN_DECALS.origin.x) / span * f32(res)
	pz := (world_z - TERRAIN_DECALS.origin.y) / span * f32(res)
	rpx := radius / span * f32(res)
	if !(rpx > 0) do return false

	x0 := max(int(math.floor(px - rpx)), 0)
	x1 := min(int(math.ceil(px + rpx)), res - 1)
	z0 := max(int(math.floor(pz - rpx)), 0)
	z1 := min(int(math.ceil(pz + rpx)), res - 1)
	if x0 > x1 || z0 > z1 do return false

	nx, nz := normal_x, normal_z
	len_n := math.sqrt(nx * nx + nz * nz)
	if len_n > 1e-6 {
		nx /= len_n
		nz /= len_n
	} else {
		nx, nz = 0, 0
	}
	depth_amt := clamp(depth, 0, 1)
	weight := clamp(strength, 0, 1)
	shoulder_amt := clamp(shoulder, 0, 1)
	exponent := 1 - 0.85 * shoulder_amt

	changed := false
	for z in z0 ..= z1 {
		for x in x0 ..= x1 {
			dx := (f32(x) + 0.5 - px) / rpx
			dz := (f32(z) + 0.5 - pz) / rpx
			d2 := dx * dx + dz * dz
			if d2 >= 1 do continue
			falloff := 1 - d2
			if shoulder_amt > 0 do falloff = math.pow_f32(falloff, exponent)
			falloff = falloff * falloff * (3 - 2 * falloff)
			w := weight * falloff
			if w <= 0 do continue

			i := z * res + x
			old := TERRAIN_DECALS.texels[i]
			old_cov := f32(old >> 24) / 255
			old_nx := decode_snorm8(u8(old & 0xFF))
			old_nz := decode_snorm8(u8((old >> 8) & 0xFF))
			old_depth := f32((old >> 16) & 0xFF) / 255

			new_cov := clamp(old_cov + w, 0, 1)
			blend := new_cov > 0 ? w / new_cov : 0
			mx := old_nx + (nx - old_nx) * blend
			mz := old_nz + (nz - old_nz) * blend
			l := math.sqrt(mx * mx + mz * mz)
			if l > 1e-6 {
				mx /= l
				mz /= l
			}
			new_depth := max(old_depth, depth_amt)
			TERRAIN_DECALS.texels[i] = pack_decal(mx, mz, new_depth, new_cov)
			changed = true
		}
	}
	if changed do TERRAIN_DECALS.revision += 1
	return changed
}

// terrain_decals_sample decodes the nearest texel at a world XZ point.
terrain_decals_sample :: proc(world_x, world_z: f32) -> (sample: Terrain_Decal_Sample, ok: bool) {
	sync.mutex_lock(&TERRAIN_DECALS.lock)
	defer sync.mutex_unlock(&TERRAIN_DECALS.lock)
	res := int(TERRAIN_DECALS.resolution)
	if res == 0 || TERRAIN_DECALS.texels == nil || !(TERRAIN_DECALS.span > 0) do return {}, false

	u := (world_x - TERRAIN_DECALS.origin.x) / TERRAIN_DECALS.span
	v := (world_z - TERRAIN_DECALS.origin.y) / TERRAIN_DECALS.span
	if u < 0 || v < 0 || u >= 1 || v >= 1 do return {}, false
	x := clamp(int(u * f32(res)), 0, res - 1)
	z := clamp(int(v * f32(res)), 0, res - 1)
	texel := TERRAIN_DECALS.texels[z * res + x]
	sample.coverage = f32(texel >> 24) / 255
	sample.normal = {
		decode_snorm8(u8(texel & 0xFF)),
		decode_snorm8(u8((texel >> 8) & 0xFF)),
	}
	sample.depth = f32((texel >> 16) & 0xFF) / 255
	return sample, true
}

// terrain_decals_upload_slot writes this frame slot's decal buffer and publishes
// the layer through the terrain root. The render thread calls it while it holds
// instance 0's lock (so the lock order is mesh -> decals; nothing takes them the
// other way around).
@(private)
terrain_decals_upload_slot :: proc(slot: int, root: ^Terrain_Root) {
	st := &DEBUG_STATE
	sync.mutex_lock(&TERRAIN_DECALS.lock)
	defer sync.mutex_unlock(&TERRAIN_DECALS.lock)

	if TERRAIN_DECALS.resolution == 0 || TERRAIN_DECALS.texels == nil ||
	   st.terrain_decal_buffers[slot].allocation == nil ||
	   st.terrain_decal_mapped[slot] == nil {
		root.decals = 0
		root.decal = {0, 0, 0, 0}
		return
	}

	root.decals = u64(st.terrain_decal_buffers[slot].device_address)
	root.pad0 = 0
	root.decal = {
		TERRAIN_DECALS.origin.x,
		TERRAIN_DECALS.origin.y,
		f32(TERRAIN_DECALS.resolution),
		TERRAIN_DECALS.span,
	}
	if st.terrain_slot_decal_revision[slot] == TERRAIN_DECALS.revision do return

	dst := cast([^]u32)st.terrain_decal_mapped[slot]
	copy(dst[:len(TERRAIN_DECALS.texels)], TERRAIN_DECALS.texels)
	st.terrain_slot_decal_revision[slot] = TERRAIN_DECALS.revision
	_ = vma.FlushAllocation(
		BF_GPU_STATE.vulkan.allocator,
		st.terrain_decal_buffers[slot].allocation,
		0,
		vk.DeviceSize(len(TERRAIN_DECALS.texels) * size_of(u32)),
	)
}

@(private)
pack_decal :: #force_inline proc(nx, nz, depth, coverage: f32) -> u32 {
	r := u32(clamp(nx * 0.5 + 0.5, 0, 1) * 255 + 0.5)
	g := u32(clamp(nz * 0.5 + 0.5, 0, 1) * 255 + 0.5)
	b := u32(clamp(depth, 0, 1) * 255 + 0.5)
	a := u32(clamp(coverage, 0, 1) * 255 + 0.5)
	return r | (g << 8) | (b << 16) | (a << 24)
}

@(private)
decode_snorm8 :: #force_inline proc(v: u8) -> f32 {
	return f32(v) / 255 * 2 - 1
}
