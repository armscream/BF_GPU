// Engine/src/Modules/BF_GPU/Gpu_Anim.odin
//
// GPU animation graph evaluation contract shared with
// Shaders/Passes/Animation/AnimBlend.comp.
//
// The graph runtime authors one Gpu_Anim_Params entry per render slot each
// frame. The blend pass resolves that program into the packed clip slots the
// palette pass consumes (clip index, weight, start time, play rate), so clip
// selection and blend weighting happen on the GPU instead of the host. Direct
// playback is mode 0; a state machine will later write the same struct from a
// GPU pass, which is why the per-slot table lives on the GPU.

package BF_GPU

// ANIM_MAX_SAMPLES bounds a blend node's sample table (the 2D path caps at the
// palette's four slots).
ANIM_MAX_SAMPLES :: 8

// Blend program modes. DIRECT copies the authored clip slots through unchanged;
// BLEND_1D interpolates the two samples bracketing blend_x; BLEND_2D weights up
// to four samples by inverse distance from (blend_x, blend_y). OFF clears the
// slot so the mesh renders in its rest pose.
ANIM_MODE_DIRECT :: u32(0)
ANIM_MODE_BLEND_1D :: u32(1)
ANIM_MODE_BLEND_2D :: u32(2)
ANIM_MODE_OFF :: u32(0xFFFFFFFF)

// Gpu_Anim_Params mirrors AnimBlend.comp::GpuAnimParams. Scalar arrays keep the
// std430 stride at 208 bytes; 16-byte-aligned vector forms would pad it.
Gpu_Anim_Params :: struct {
	mode:          u32,
	sample_count:  u32,
	direct_count:  u32,
	_pad0:         u32,
	blend_x:       f32,
	blend_y:       f32,
	speed:         f32,
	_pad1:         f32,
	direct_clip:   [SKIN_MAX_BLEND_CLIPS]u32,
	direct_weight: [SKIN_MAX_BLEND_CLIPS]f32,
	direct_start:  [SKIN_MAX_BLEND_CLIPS]f32,
	samples:       [ANIM_MAX_SAMPLES]u32,
	thresholds:    [ANIM_MAX_SAMPLES]f32,
	positions:     [ANIM_MAX_SAMPLES * 2]f32,
}

#assert(size_of(Gpu_Anim_Params) == 208)

// gpu_anim_clear_program resets a playback's authored blend program back to
// direct playback so a previously blended entity does not keep stale samples.
@(private)
gpu_anim_clear_program :: proc(pb: ^Skin_Playback) {
	pb.mode = ANIM_MODE_DIRECT
	pb.sample_count = 0
	pb.blend_x = 0
	pb.blend_y = 0
	for i in 0 ..< ANIM_MAX_SAMPLES {
		pb.samples[i] = 0
		pb.thresholds[i] = 0
		pb.positions[i * 2] = 0
		pb.positions[i * 2 + 1] = 0
	}
}

// gpu_entity_set_blend_1d starts a float-driven one-dimensional blend. `clips`
// pairs with `thresholds`; the pairs are sorted by threshold here so the GPU
// pass can rely on ascending order. Returns false on a bad clip or mismatched
// array lengths.
gpu_entity_set_blend_1d :: proc(
	gpu: ^GPU_Scene,
	entity: Entity,
	clips: []u32,
	thresholds: []f32,
	param: f32,
) -> bool {
	if gpu == nil do return false
	count := len(clips)
	if count == 0 || count > ANIM_MAX_SAMPLES || len(thresholds) != count do return false

	skin_index := gpu_entity_skin_model(gpu, entity)
	if skin_index == Gpu_SKIN_MODEL_ROOT || skin_index >= u32(len(gpu.skin_models)) do return false
	clip_limit := gpu.skin_models[skin_index].clip_count
	for clip in clips {
		if clip >= clip_limit do return false
	}

	local_clips: [ANIM_MAX_SAMPLES]u32
	local_thresholds: [ANIM_MAX_SAMPLES]f32
	for i in 0 ..< count {
		local_clips[i] = clips[i]
		local_thresholds[i] = thresholds[i]
	}
	// Insertion sort: blend spaces author thresholds in any order.
	for i in 1 ..< count {
		key_clip := local_clips[i]
		key_threshold := local_thresholds[i]
		j := i
		for j > 0 && local_thresholds[j - 1] > key_threshold {
			local_clips[j] = local_clips[j - 1]
			local_thresholds[j] = local_thresholds[j - 1]
			j -= 1
		}
		local_clips[j] = key_clip
		local_thresholds[j] = key_threshold
	}

	pb := gpu_skin_playback_get(gpu, entity)
	gpu_anim_clear_program(&pb)
	pb.mode = ANIM_MODE_BLEND_1D
	pb.sample_count = u32(count)
	pb.blend_x = param
	for i in 0 ..< count {
		pb.samples[i] = local_clips[i]
		pb.thresholds[i] = local_thresholds[i]
	}
	gpu.skin_playbacks[u32(entity.ix)] = pb
	return true
}

// gpu_entity_set_blend_2d starts an inverse-distance two-dimensional blend. The
// sample count is capped at the four palette slots. Returns false on a bad clip
// or mismatched array lengths.
gpu_entity_set_blend_2d :: proc(
	gpu: ^GPU_Scene,
	entity: Entity,
	clips: []u32,
	xs: []f32,
	ys: []f32,
	x: f32,
	y: f32,
) -> bool {
	if gpu == nil do return false
	count := len(clips)
	if count == 0 || count > SKIN_MAX_BLEND_CLIPS do return false
	if len(xs) != count || len(ys) != count do return false

	skin_index := gpu_entity_skin_model(gpu, entity)
	if skin_index == Gpu_SKIN_MODEL_ROOT || skin_index >= u32(len(gpu.skin_models)) do return false
	clip_limit := gpu.skin_models[skin_index].clip_count
	for clip in clips {
		if clip >= clip_limit do return false
	}

	pb := gpu_skin_playback_get(gpu, entity)
	gpu_anim_clear_program(&pb)
	pb.mode = ANIM_MODE_BLEND_2D
	pb.sample_count = u32(count)
	pb.blend_x = x
	pb.blend_y = y
	for i in 0 ..< count {
		pb.samples[i] = clips[i]
		pb.positions[i * 2] = xs[i]
		pb.positions[i * 2 + 1] = ys[i]
	}
	gpu.skin_playbacks[u32(entity.ix)] = pb
	return true
}

// gpu_entity_clear_blend returns an entity to direct playback of its current
// clips (the most recent play/blend call keeps its slots).
gpu_entity_clear_blend :: proc(gpu: ^GPU_Scene, entity: Entity) -> bool {
	if gpu == nil do return false
	pb := gpu_skin_playback_get(gpu, entity)
	gpu_anim_clear_program(&pb)
	gpu.skin_playbacks[u32(entity.ix)] = pb
	return true
}

// gpu_anim_param_from_playback lowers the authored playback into the per-slot
// GPU program. Direct playback copies the clip slots; blend modes carry the
// sample table, and the pass computes the resolved slots.
@(private)
gpu_anim_param_from_playback :: proc(pb: Skin_Playback) -> Gpu_Anim_Params {
	params := Gpu_Anim_Params {
		mode         = pb.mode,
		sample_count = pb.sample_count,
		blend_x      = pb.blend_x,
		blend_y      = pb.blend_y,
		speed        = pb.play_rate,
	}
	count := 0
	for i in 0 ..< SKIN_MAX_BLEND_CLIPS {
		params.direct_clip[i] = pb.clip_index[i]
		params.direct_weight[i] = pb.weight[i]
		params.direct_start[i] = pb.start[i]
		if pb.weight[i] > 0 do count += 1
	}
	params.direct_count = u32(count)
	for i in 0 ..< ANIM_MAX_SAMPLES {
		params.samples[i] = pb.samples[i]
		params.thresholds[i] = pb.thresholds[i]
		params.positions[i * 2] = pb.positions[i * 2]
		params.positions[i * 2 + 1] = pb.positions[i * 2 + 1]
	}
	return params
}

