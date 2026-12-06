// Engine/src/Modules/BF_GPU/Gpu_Skin.odin
//
// GPU-side skinning contract shared with Shaders/Passes/Animation/SkinPalette.comp.
//
// One Gpu_Skin_Model per skinned asset carries the skeleton, inverse bind and
// per-vertex bindings. One Gpu_Skin_Instance per animated render slot carries
// the playback state the palette pass reads: up to four clip slots with
// weights and start times, plus the instance's palette block. The pass runs
// one workgroup per instance and composes the blended pose on the GPU.

package BF_GPU

import "core:mem"
import "core:strings"
import "core:time"

// x = parent joint index (0xFFFFFFFF for a root); yzw reserved.
Gpu_Skeleton_Joint :: struct {
	meta: [4]u32,
}

// Rest-pose local TRS; rotation is a quaternion (x, y, z, w).
Gpu_Skeleton_Rest :: struct {
	position: [4]f32,
	rotation: [4]f32,
	scale:    [4]f32,
}

// Clip sample; same layout as the rest pose so one decoder handles both.
Gpu_Clip_Frame :: struct {
	position: [4]f32,
	rotation: [4]f32,
	scale:    [4]f32,
}

// One joint's 3x4 skinning matrix (three columns of four floats).
Gpu_Skin_Palette :: struct {
	m: [12]f32,
}

Gpu_SKIN_MODEL_ROOT :: u32(0xFFFFFFFF)
SKIN_MAX_BLEND_CLIPS :: 4
SKIN_CLIP_DESTROY_DELAY :: 8 // frames a retired clip buffer stays alive
SKIN_CLIP_RESIDENCY_GRACE :: 120 // frames an unused resident clip survives

// Gpu_Skin_Model mirrors SkinPalette.comp::GpuSkinModel.
Gpu_Skin_Model :: struct {
	skeleton_joints:       u64,
	skeleton_rest:         u64,
	skeleton_inverse_bind: u64,
	skin_data:             u64,
	joint_count:           u32,
	clip_base:             u32,
	clip_count:            u32,
	is_skinned:            u32,
}

// Gpu_Skin_Clip mirrors SkinPalette.comp::GpuSkinClip. The pass treats a clip
// as non-resident when `frame_count` is 0 (the host zeroes it while no frame
// buffer is uploaded); such clips fall back to the rest pose. `frames` stays a
// plain device address here and becomes a typed buffer reference in the shader.
Gpu_Skin_Clip :: struct {
	frames:      u64,
	frame_count: u32,
	sample_rate: f32,
	loop:        u32,
	_pad:        u32,
}

// Gpu_Skin_Instance mirrors SkinPalette.comp::GpuSkinInstance.
Gpu_Skin_Instance :: struct {
	skin_model_index: u32,
	palette_base:     u32,
	joint_count:      u32,
	clip_count:       u32,
	clip_index:       [SKIN_MAX_BLEND_CLIPS]u32,
	clip_weight:      [SKIN_MAX_BLEND_CLIPS]f32,
	clip_start:       [SKIN_MAX_BLEND_CLIPS]f32, // absolute seconds
	play_rate:        f32,
	_pad:             f32,
}

#assert(size_of(Gpu_Skeleton_Joint) == 16)
#assert(size_of(Gpu_Skeleton_Rest) == 48)
#assert(size_of(Gpu_Clip_Frame) == 48)
#assert(size_of(Gpu_Skin_Palette) == 48)
#assert(size_of(Gpu_Skin_Model) == 48)
#assert(size_of(Gpu_Skin_Clip) == 24)
#assert(size_of(Gpu_Skin_Instance) == 72)

//* Host-side playback and clip residency.

// Skin_Clip is one cooked .bANIM bound to a skeleton. `cpu_frames` stays
// resident so an evicted GPU buffer can be re-uploaded without touching disk.
Skin_Clip :: struct {
	name:        string, // owned by the GPU scene allocator
	cpu_frames:  []Gpu_Clip_Frame, // owned by the GPU scene allocator
	frame_count: u32,
	sample_rate: f32,
	duration:    f32,
	loop:        u32,
	table_index: u32, // index into GPU_Scene.skin_clip_table
	handle:      Gpu_Buffer_Handle,
	frames:      u64,
	resident:    bool,
	needed:      bool,
	last_used:   u64,
}

// Skin_Model_Clips is the per-asset clip table, parallel to GPU_Scene.skin_models.
Skin_Model_Clips :: struct {
	clips: [dynamic]Skin_Clip,
}

// Skin_Playback is the authored per-entity state. The graph runtime writes
// these fields; the renderer copies them into the instance table each frame.
Skin_Playback :: struct {
	clip_index: [SKIN_MAX_BLEND_CLIPS]u32,
	weight:     [SKIN_MAX_BLEND_CLIPS]f32,
	start:      [SKIN_MAX_BLEND_CLIPS]f32, // absolute seconds
	play_rate:  f32,
	curves:     [8]f32,
	// Authored blend program resolved by the GPU blend pass (Gpu_Anim.odin).
	// Mode 0 keeps the direct clip slots above; blend modes use the sample
	// table below and let the pass compute the resolved weights.
	mode:         u32,
	sample_count: u32,
	blend_x:      f32,
	blend_y:      f32,
	samples:      [ANIM_MAX_SAMPLES]u32,
	thresholds:   [ANIM_MAX_SAMPLES]f32,
	positions:    [ANIM_MAX_SAMPLES * 2]f32,
	// State machine selection (Gpu_Anim_Graph). state_graph is meaningful
	// only when mode == ANIM_MODE_STATE.
	state_graph:  u32,
	state_input0: f32,
	state_input1: f32,
}

@(private)
Retiring_Skin_Buffer :: struct {
	handle: Gpu_Buffer_Handle,
	frame:  u64,
}

// gpu_skin_now is the shared playback clock. Clip start times are expressed in
// the same units, so the palette pass can advance clips without host writes.
gpu_skin_now :: proc(gpu: ^GPU_Scene) -> f32 {
	if gpu == nil || !gpu.skin_epoch_ready do return 0
	return f32(time.duration_seconds(time.tick_since(gpu.skin_epoch)))
}

gpu_model_skin_index :: proc(gpu: ^GPU_Scene, model: GPU_Model_ID) -> u32 {
	if gpu == nil do return Gpu_SKIN_MODEL_ROOT
	if u32(model) >= u32(len(gpu.model_addresses.data)) do return Gpu_SKIN_MODEL_ROOT
	return gpu.model_addresses.data[u32(model)].skin_model_index
}

gpu_entity_skin_model :: proc(gpu: ^GPU_Scene, entity: Entity) -> u32 {
	if gpu == nil do return Gpu_SKIN_MODEL_ROOT
	index := u32(entity.ix)
	if index >= u32(len(gpu.entity_skin_model)) do return Gpu_SKIN_MODEL_ROOT
	return gpu.entity_skin_model[index]
}

gpu_skin_clip_count :: proc(gpu: ^GPU_Scene, skin_index: u32) -> int {
	if gpu == nil || skin_index == Gpu_SKIN_MODEL_ROOT do return 0
	if skin_index >= u32(len(gpu.skin_model_clips)) do return 0
	return len(gpu.skin_model_clips[skin_index].clips)
}

gpu_skin_clip_name :: proc(gpu: ^GPU_Scene, skin_index, clip_index: u32) -> string {
	if gpu == nil || skin_index == Gpu_SKIN_MODEL_ROOT do return ""
	if skin_index >= u32(len(gpu.skin_model_clips)) do return ""
	clips := gpu.skin_model_clips[skin_index].clips
	if clip_index >= u32(len(clips)) do return ""
	return clips[clip_index].name
}

@(private)
gpu_skin_default_playback :: proc(now: f32) -> Skin_Playback {
	return Skin_Playback {
		clip_index = {0, 0, 0, 0},
		weight     = {1, 0, 0, 0},
		start      = {now, now, now, now},
		play_rate  = 1,
	}
}

@(private)
gpu_skin_playback_get :: proc(gpu: ^GPU_Scene, entity: Entity) -> Skin_Playback {
	key := u32(entity.ix)
	if pb, found := gpu.skin_playbacks[key]; found do return pb
	pb := gpu_skin_default_playback(gpu_skin_now(gpu))
	gpu.skin_playbacks[key] = pb
	return pb
}

// gpu_entity_play_clip switches the entity to one clip and restarts it.
gpu_entity_play_clip :: proc(gpu: ^GPU_Scene, entity: Entity, clip_index: u32) -> bool {
	skin_index := gpu_entity_skin_model(gpu, entity)
	if skin_index == Gpu_SKIN_MODEL_ROOT || skin_index >= u32(len(gpu.skin_models)) do return false
	if clip_index >= gpu.skin_models[skin_index].clip_count do return false

	now := gpu_skin_now(gpu)
	pb := Skin_Playback {
		clip_index = {clip_index, 0, 0, 0},
		weight     = {1, 0, 0, 0},
		start      = {now, now, now, now},
		play_rate  = 1,
	}
	gpu.skin_playbacks[u32(entity.ix)] = pb
	return true
}

gpu_entity_play_clip_by_name :: proc(gpu: ^GPU_Scene, entity: Entity, name: string) -> bool {
	skin_index := gpu_entity_skin_model(gpu, entity)
	if skin_index == Gpu_SKIN_MODEL_ROOT || skin_index >= u32(len(gpu.skin_model_clips)) {
		return false
	}
	for clip, i in gpu.skin_model_clips[skin_index].clips {
		if strings.equal_fold(clip.name, name) {
			return gpu_entity_play_clip(gpu, entity, u32(i))
		}
	}
	return false
}

// gpu_entity_blend_clips starts up to four clips with the given weights. The
// palette pass normalises weights per joint, so a caller may pass unnormalised
// values. Clips all start at the same instant.
gpu_entity_blend_clips :: proc(
	gpu: ^GPU_Scene,
	entity: Entity,
	clips: []u32,
	weights: []f32,
) -> bool {
	skin_index := gpu_entity_skin_model(gpu, entity)
	if skin_index == Gpu_SKIN_MODEL_ROOT || skin_index >= u32(len(gpu.skin_models)) do return false
	count := len(clips)
	if count == 0 || count > SKIN_MAX_BLEND_CLIPS || len(weights) < count do return false

	now := gpu_skin_now(gpu)
	pb := Skin_Playback{play_rate = 1}
	for i in 0 ..< count {
		if clips[i] >= gpu.skin_models[skin_index].clip_count do return false
		pb.clip_index[i] = clips[i]
		pb.weight[i] = weights[i]
		pb.start[i] = now
	}
	gpu.skin_playbacks[u32(entity.ix)] = pb
	return true
}

gpu_entity_set_curve :: proc(gpu: ^GPU_Scene, entity: Entity, index: int, value: f32) -> bool {
	if gpu == nil || index < 0 || index >= len(Skin_Playback{}.curves) do return false
	pb := gpu_skin_playback_get(gpu, entity)
	pb.curves[index] = value
	gpu.skin_playbacks[u32(entity.ix)] = pb
	return true
}

gpu_entity_curve :: proc(gpu: ^GPU_Scene, entity: Entity, index: int) -> f32 {
	if gpu == nil || index < 0 || index >= len(Skin_Playback{}.curves) do return 0
	if pb, found := gpu.skin_playbacks[u32(entity.ix)]; found do return pb.curves[index]
	return 0
}

// gpu_skin_update builds the per-slot instance table from the render scene.
// Runs once per frame after the slot writes; the upload pass copies the table
// and reserves one palette block per skinned slot.
gpu_skin_update :: proc(gpu: ^GPU_Scene, scene: ^Render_Scene) {
	if gpu == nil || scene == nil do return

	gpu.skin_frame += 1
	gpu.skin_palette_joints = 0
	gpu.skin_max_joints = 0

	for &model_clips in gpu.skin_model_clips {
		for &clip in model_clips.clips do clip.needed = false
	}

	slot_count := len(scene.instances)
	gpu.skin_instance_count = u32(slot_count)
	if len(gpu.skin_instances) < slot_count {
		grow := slot_count - len(gpu.skin_instances)
		for _ in 0 ..< grow {
			append(&gpu.skin_instances, Gpu_Skin_Instance{skin_model_index = Gpu_SKIN_MODEL_ROOT})
		}
	}
	// Entries beyond the live slot window are not dispatched after the upload
	// count is clamped to slot_count.
	for i in 0 ..< slot_count {
		gpu.skin_instances[i] = Gpu_Skin_Instance{skin_model_index = Gpu_SKIN_MODEL_ROOT}
	}
	if len(gpu.anim_params) < slot_count {
		grow := slot_count - len(gpu.anim_params)
		for _ in 0 ..< grow {
			append(&gpu.anim_params, Gpu_Anim_Params{mode = ANIM_MODE_OFF})
		}
	}
	for i in 0 ..< slot_count {
		gpu.anim_params[i] = Gpu_Anim_Params{mode = ANIM_MODE_OFF}
	}
	if len(gpu.anim_state_inputs) < slot_count {
		grow := slot_count - len(gpu.anim_state_inputs)
		for _ in 0 ..< grow {
			append(&gpu.anim_state_inputs, Gpu_Anim_State_Input{})
		}
	}
	for i in 0 ..< slot_count {
		gpu.anim_state_inputs[i] = Gpu_Anim_State_Input{}
	}

	now := gpu_skin_now(gpu)
	for instance, slot in scene.instances {
		if .Live not_in instance.flags do continue
		entity_index := u32(instance.entity.ix)
		gpu_skin_reserve_entity(gpu, entity_index)

		skin_index := gpu_model_skin_index(gpu, instance.gpu_model)
		if skin_index == Gpu_SKIN_MODEL_ROOT ||
		   skin_index >= u32(len(gpu.skin_models)) ||
		   gpu.skin_models[skin_index].joint_count == 0 ||
		   gpu.skin_models[skin_index].is_skinned == 0 {
			gpu.skin_instance_sparse[entity_index] = INVALID_INDEX
			gpu.entity_skin_model[entity_index] = Gpu_SKIN_MODEL_ROOT
			continue
		}

		gpu.skin_instance_sparse[entity_index] = u32(slot)
		gpu.entity_skin_model[entity_index] = skin_index

		inst := &gpu.skin_instances[slot]
		inst.skin_model_index = skin_index
		inst.palette_base = gpu.skin_palette_joints
		inst.joint_count = gpu.skin_models[skin_index].joint_count
		gpu.skin_palette_joints += inst.joint_count
		if inst.joint_count > gpu.skin_max_joints do gpu.skin_max_joints = inst.joint_count

		pb, found := gpu.skin_playbacks[entity_index]
		if !found {
			pb = gpu_skin_default_playback(now)
			gpu.skin_playbacks[entity_index] = pb
		}
		inst.play_rate = pb.play_rate

		clip_count := gpu.skin_models[skin_index].clip_count
		inst.clip_count = 0
		for blend in 0 ..< SKIN_MAX_BLEND_CLIPS {
			if pb.weight[blend] <= 0 do continue
			clip_index := pb.clip_index[blend]
			if clip_index >= clip_count do continue
			inst.clip_index[blend] = clip_index
			inst.clip_weight[blend] = pb.weight[blend]
			inst.clip_start[blend] = pb.start[blend]
			inst.clip_count += 1

			if skin_index < u32(len(gpu.skin_model_clips)) {
				clips := gpu.skin_model_clips[skin_index].clips
				if clip_index < u32(len(clips)) {
					clips[clip_index].needed = true
					clips[clip_index].last_used = gpu.skin_frame
				}
			}
		}
		// The GPU blend pass overwrites the packed slots for blend modes; the
		// direct slots above remain the fallback when the pass is unavailable.
		if pb.mode == ANIM_MODE_STATE {
			// State slots resolve in the state pass. Keep a direct fallback in
			// the blend program so a skipped state pass still draws clip 0.
			fallback := pb
			fallback.mode = ANIM_MODE_DIRECT
			gpu.anim_params[slot] = gpu_anim_param_from_playback(fallback)
			gpu.anim_state_inputs[slot] = Gpu_Anim_State_Input {
				graph_index = pb.state_graph,
				enabled     = 1,
				input0      = pb.state_input0,
				input1      = pb.state_input1,
			}
			gpu_skin_mark_state_clips(gpu, skin_index, pb.state_graph)
		} else {
			gpu.anim_params[slot] = gpu_anim_param_from_playback(pb)
			gpu.anim_state_inputs[slot] = Gpu_Anim_State_Input{}
		}
	}
}

@(private)
gpu_skin_reserve_entity :: proc(gpu: ^GPU_Scene, entity_index: u32) {
	for len(gpu.skin_instance_sparse) <= int(entity_index) {
		append(&gpu.skin_instance_sparse, INVALID_INDEX)
	}
	for len(gpu.entity_skin_model) <= int(entity_index) {
		append(&gpu.entity_skin_model, Gpu_SKIN_MODEL_ROOT)
	}
}

// gpu_skin_mark_state_clips keeps every clip a state machine can sample
// resident, so a transition never lands on an evicted clip.
@(private)
gpu_skin_mark_state_clips :: proc(gpu: ^GPU_Scene, skin_index, graph_index: u32) {
	if graph_index >= u32(len(gpu.anim_graphs)) do return
	if skin_index >= u32(len(gpu.skin_model_clips)) do return
	g := &gpu.anim_graphs[graph_index]
	nodes := min(int(g.node_count), ANIM_MAX_NODES)
	for i in 0 ..< nodes {
		if g.nodes[i].kind != ANIM_NODE_CLIP do continue
		ci := g.nodes[i].clip
		if ci >= u32(len(gpu.skin_model_clips[skin_index].clips)) do continue
		gpu.skin_model_clips[skin_index].clips[ci].needed = true
		gpu.skin_model_clips[skin_index].clips[ci].last_used = gpu.skin_frame
	}
}

// gpu_skin_residency_step uploads clips referenced by the current instance
// table and evicts clips unused for SKIN_CLIP_RESIDENCY_GRACE frames. Runs on
// the asset-loader step (backend access) once per frame.
gpu_skin_residency_step :: proc(backend: ^GPU_Backend, gpu: ^GPU_Scene) {
	if backend == nil || gpu == nil do return

	for &model_clips in gpu.skin_model_clips {
		for &clip in model_clips.clips {
			if clip.needed {
				clip.last_used = gpu.skin_frame
				if !clip.resident do gpu_skin_clip_upload(backend, gpu, &clip)
			} else if clip.resident && gpu.skin_frame > clip.last_used + SKIN_CLIP_RESIDENCY_GRACE {
				gpu_skin_clip_evict(gpu, &clip)
			}
			if clip.table_index < u32(len(gpu.skin_clip_table)) {
				// Non-resident clips publish frame_count = 0 so the palette pass
				// skips them without needing to null-test the address (the shader
				// holds `frames` as a buffer reference, not a 64-bit integer).
				frame_count: u32 = clip.resident ? clip.frame_count : 0
				gpu.skin_clip_table[clip.table_index] = Gpu_Skin_Clip {
					frames      = clip.resident ? clip.frames : 0,
					frame_count = frame_count,
					sample_rate = clip.sample_rate,
					loop        = clip.loop,
				}
			}
		}
	}

	// Retired buffers stay alive until every submission that could read them
	// has completed.
	write := 0
	for &retiring in gpu.retiring_skin_clip_buffers {
		if gpu.skin_frame >= retiring.frame {
			backend.destroy_buffer(retiring.handle)
			continue
		}
		gpu.retiring_skin_clip_buffers[write] = retiring
		write += 1
	}
	resize(&gpu.retiring_skin_clip_buffers, write)
}

@(private)
gpu_skin_clip_upload :: proc(backend: ^GPU_Backend, gpu: ^GPU_Scene, clip: ^Skin_Clip) -> bool {
	if clip == nil || len(clip.cpu_frames) == 0 do return false
	bytes := mem.byte_slice(raw_data(clip.cpu_frames), len(clip.cpu_frames) * size_of(Gpu_Clip_Frame))
	usage := Gpu_Buffer_Usage{.Storage_Buffer, .Shader_Device_Address}
	handle := backend.create_asset_buffer(usage, u64(len(bytes)), 16)
	if handle == Gpu_Buffer_Handle(0) do return false
	if !queue_asset_upload(gpu, handle, bytes) {
		backend.destroy_buffer(handle)
		return false
	}
	clip.handle = handle
	clip.frames = backend.get_device_address(handle)
	clip.resident = true
	return true
}

@(private)
gpu_skin_clip_evict :: proc(gpu: ^GPU_Scene, clip: ^Skin_Clip) {
	if clip == nil do return
	clip.resident = false
	clip.frames = 0
	if clip.handle != Gpu_Buffer_Handle(0) {
		append(&gpu.retiring_skin_clip_buffers, Retiring_Skin_Buffer {
			handle = clip.handle,
			frame  = gpu.skin_frame + SKIN_CLIP_DESTROY_DELAY,
		})
		clip.handle = Gpu_Buffer_Handle(0)
	}
}
