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

import "core:fmt"
import "core:mem"
import "core:os"
import "core:strconv"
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
SKIN_NO_HIDDEN_JOINT :: u32(0xFFFFFFFF)
SKIN_MAX_BLEND_CLIPS :: 4
SKIN_MAX_HIDDEN_BONES :: 8
SKIN_MAX_LOOK_AT_BONES :: 4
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
	hidden_joints:    [SKIN_MAX_HIDDEN_BONES]u32,
	look_at_count:    u32,
	look_at_joint:    [SKIN_MAX_LOOK_AT_BONES]u32,
	look_at_rotation: [SKIN_MAX_LOOK_AT_BONES * 4]f32,
}

#assert(size_of(Gpu_Skeleton_Joint) == 16)
#assert(size_of(Gpu_Skeleton_Rest) == 48)
#assert(size_of(Gpu_Clip_Frame) == 48)
#assert(size_of(Gpu_Skin_Palette) == 48)
#assert(size_of(Gpu_Skin_Model) == 48)
#assert(size_of(Gpu_Skin_Clip) == 24)
#assert(size_of(Gpu_Skin_Instance) == 188)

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

// Skin_Model_Source is the CPU-side skeleton the socket evaluator reads: joint
// parents, rest-pose locals and joint names. Parallel to GPU_Scene.skin_models.
// The GPU pose is evaluated in SkinPalette.comp; a socket needs the same pose on
// the CPU, so this keeps the inputs resident.
Skin_Model_Source :: struct {
	joint_parent:  []u32,
	rest:          []Gpu_Clip_Frame,
	joint_names:   []string,
	// joint_aliases holds each joint's pre-rename name (empty when none), so
	// socket lookups from before an armature rename keep resolving.
	joint_aliases: []string,
	// sockets are authored named local transforms attached to a joint or the
	// mesh root (parent == ASSET_SOCKET_ROOT). Names are owned.
	sockets:       []Socket_Source,
}

// Skin_Playback is the authored per-entity state. The graph runtime writes
// these fields; the renderer copies them into the instance table each frame.
Skin_Playback :: struct {
	clip_index: [SKIN_MAX_BLEND_CLIPS]u32,
	weight:     [SKIN_MAX_BLEND_CLIPS]f32,
	start:    [SKIN_MAX_BLEND_CLIPS]f32, // absolute seconds
	play_rate:  f32,
	paused_rate: f32,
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
	hidden_joints: [SKIN_MAX_HIDDEN_BONES]u32,
}

@(private)
Retiring_Skin_Buffer :: struct {
	handle:      Gpu_Buffer_Handle,
	gfx_tag:     u64,
	compute_tag: u64,
	ready_frame: u64,
}

// gpu_skin_now is the shared playback clock. Clip start times are expressed in
// the same units, so the palette pass can advance clips without host writes.
gpu_skin_now :: proc(gpu: ^GPU_Scene) -> f32 {
	if gpu == nil || !gpu.skin_epoch_ready do return 0
	return f32(time.duration_seconds(time.tick_since(gpu.skin_epoch)))
}

gpu_model_skin_index :: proc(gpu: ^GPU_Scene, model: GPU_Model_ID) -> u32 {
	if gpu == nil do return Gpu_SKIN_MODEL_ROOT
	if model == GPU_MODEL_INVALID do return Gpu_SKIN_MODEL_ROOT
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
skin_no_hidden_joints :: proc() -> [SKIN_MAX_HIDDEN_BONES]u32 {
	out: [SKIN_MAX_HIDDEN_BONES]u32
	for i in 0 ..< SKIN_MAX_HIDDEN_BONES do out[i] = SKIN_NO_HIDDEN_JOINT
	return out
}

gpu_skin_default_playback :: proc(now: f32) -> Skin_Playback {
	return Skin_Playback {
		clip_index    = {0, 0, 0, 0},
		weight        = {1, 0, 0, 0},
		start         = {now, now, now, now},
		play_rate     = 1,
		hidden_joints = skin_no_hidden_joints(),
	}
}

// Capture harness: BF_SKIN_CLIP, BF_SKIN_RATE, BF_SKIN_TIME,
// BF_SKIN_BLEND=<a>,<b>,<wa> and BF_SKIN_FREEZE=<seconds> override the default
// playback for every skinned entity, so a cook can be exercised at fixed clip
// indices, rates, blend weights and sampled times without a gameplay caller.
// FREEZE re-anchors the clock every frame, so a capture lands on the same pose
// however long the run took. Unset in normal runs.
@(private)
SKIN_TEST_READ: bool
@(private)
SKIN_TEST_ACTIVE: bool
@(private)
Skin_Test :: struct {
	clip:        u32,
	rate:        f32,
	time:        f32,
	blend:       bool,
	blend_a:     u32,
	blend_b:     u32,
	blend_w:     f32,
	freeze:      bool,
	freeze_time: f32,
}

@(private)
SKIN_TEST: Skin_Test

@(private)
skin_test_parse_blend :: proc(value: string) -> (a, b: u32, w: f32, ok: bool) {
	parts := strings.split(value, ",", context.temp_allocator)
	defer delete(parts, context.temp_allocator)
	if len(parts) < 3 do return 0, 0, 0, false
	av, aok := strconv.parse_uint(strings.trim_space(parts[0]), 10)
	bv, bok := strconv.parse_uint(strings.trim_space(parts[1]), 10)
	wv, wok := strconv.parse_f32(strings.trim_space(parts[2]))
	if !aok || !bok || !wok do return 0, 0, 0, false
	return u32(av), u32(bv), clamp(wv, 0, 1), true
}

@(private)
skin_test_read :: proc() -> ^Skin_Test {
	if !SKIN_TEST_READ {
		SKIN_TEST_READ = true
		SKIN_TEST.rate = 1
		if raw := os.get_env_alloc("BF_SKIN_CLIP", context.temp_allocator); len(raw) > 0 {
			if v, ok := strconv.parse_uint(raw, 10); ok {
				SKIN_TEST.clip = u32(v)
				SKIN_TEST_ACTIVE = true
			}
		}
		if raw := os.get_env_alloc("BF_SKIN_RATE", context.temp_allocator); len(raw) > 0 {
			if v, ok := strconv.parse_f32(raw); ok {
				SKIN_TEST.rate = v
				SKIN_TEST_ACTIVE = true
			}
		}
		if raw := os.get_env_alloc("BF_SKIN_TIME", context.temp_allocator); len(raw) > 0 {
			if v, ok := strconv.parse_f32(raw); ok {
				SKIN_TEST.time = v
				SKIN_TEST_ACTIVE = true
			}
		}
		if raw := os.get_env_alloc("BF_SKIN_BLEND", context.temp_allocator); len(raw) > 0 {
			if a, b, w, ok := skin_test_parse_blend(raw); ok {
				SKIN_TEST.blend = true
				SKIN_TEST.blend_a = a
				SKIN_TEST.blend_b = b
				SKIN_TEST.blend_w = w
				SKIN_TEST_ACTIVE = true
			}
		}
		if raw := os.get_env_alloc("BF_SKIN_FREEZE", context.temp_allocator); len(raw) > 0 {
			if v, ok := strconv.parse_f32(raw); ok {
				SKIN_TEST.freeze = true
				SKIN_TEST.freeze_time = v
				SKIN_TEST_ACTIVE = true
			}
		}
	}
	return &SKIN_TEST
}

@(private)
skin_apply_test_playback :: proc(pb: ^Skin_Playback, now: f32) {
	t := skin_test_read()
	if !SKIN_TEST_ACTIVE do return
	start := now - t.time
	pb.clip_index = {t.clip, 0, 0, 0}
	pb.weight = {1, 0, 0, 0}
	pb.start = {start, start, start, start}
	pb.play_rate = t.rate
	if t.blend {
		pb.clip_index = {t.blend_a, t.blend_b, 0, 0}
		pb.weight = {t.blend_w, 1 - t.blend_w, 0, 0}
	}
}

@(private)
SKIN_CLIP_LOG_DONE: bool
@(private)
SKIN_PACK_LOG_DONE: bool

@(private = "package")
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
	hidden := skin_no_hidden_joints()
	if existing, found := gpu.skin_playbacks[u32(entity.ix)]; found do hidden = existing.hidden_joints
	pb := Skin_Playback {
		clip_index    = {clip_index, 0, 0, 0},
		weight        = {1, 0, 0, 0},
		start         = {now, now, now, now},
		play_rate     = 1,
		hidden_joints = hidden,
	}
	gpu.skin_playbacks[u32(entity.ix)] = pb
	return true
}

gpu_entity_find_clip :: proc(gpu: ^GPU_Scene, entity: Entity, name: string) -> (u32, bool) {
	skin_index := gpu_entity_skin_model(gpu, entity)
	if skin_index == Gpu_SKIN_MODEL_ROOT || skin_index >= u32(len(gpu.skin_model_clips)) {
		return 0, false
	}
	for clip, i in gpu.skin_model_clips[skin_index].clips {
		if strings.equal_fold(clip.name, name) do return u32(i), true
	}
	return 0, false
}

gpu_entity_play_clip_by_name :: proc(gpu: ^GPU_Scene, entity: Entity, name: string) -> bool {
	clip_index, ok := gpu_entity_find_clip(gpu, entity, name)
	if !ok do return false
	return gpu_entity_play_clip(gpu, entity, clip_index)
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
	pb := Skin_Playback{play_rate = 1, hidden_joints = skin_no_hidden_joints()}
	existing, found := gpu.skin_playbacks[u32(entity.ix)]
	if found do pb.hidden_joints = existing.hidden_joints
	for i in 0 ..< count {
		if clips[i] >= gpu.skin_models[skin_index].clip_count do return false
		start := now
		if found {
			// Keep the phase of clips that were already playing so a continuous
			// per-frame weight blend does not restart the animation.
			for slot in 0 ..< SKIN_MAX_BLEND_CLIPS {
				if existing.weight[slot] > 0 && existing.clip_index[slot] == clips[i] {
					start = existing.start[slot]
					break
				}
			}
		}
		pb.clip_index[i] = clips[i]
		pb.weight[i] = weights[i]
		pb.start[i] = start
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
	gpu.frame_has_skinned = false

	for &model_clips in gpu.skin_model_clips {
		for &clip in model_clips.clips do clip.needed = false
	}

	slot_count := len(scene.instances)
	gpu.skin_instance_count = u32(slot_count)
	clear(&gpu.skin_slot_list)
	if len(gpu.skin_instances) < slot_count {
		grow := slot_count - len(gpu.skin_instances)
		for _ in 0 ..< grow {
			append(&gpu.skin_instances, Gpu_Skin_Instance{
				skin_model_index = Gpu_SKIN_MODEL_ROOT,
				hidden_joints    = skin_no_hidden_joints(),
			})
		}
	}
	// Entries beyond the live slot window are not dispatched after the upload
	// count is clamped to slot_count.
	for i in 0 ..< slot_count {
		gpu.skin_instances[i] = Gpu_Skin_Instance{
			skin_model_index = Gpu_SKIN_MODEL_ROOT,
			hidden_joints    = skin_no_hidden_joints(),
		}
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
		gpu.frame_has_skinned = true
		append(&gpu.skin_slot_list, u32(slot))

		inst := &gpu.skin_instances[slot]
		inst.skin_model_index = skin_index
		inst.palette_base = gpu.skin_palette_joints
		inst.joint_count = gpu.skin_models[skin_index].joint_count
		gpu.skin_palette_joints += inst.joint_count
		if inst.joint_count > gpu.skin_max_joints do gpu.skin_max_joints = inst.joint_count

		pb, found := gpu.skin_playbacks[entity_index]
		if !found {
			pb = gpu_skin_default_playback(now)
			skin_apply_test_playback(&pb, now)
			gpu.skin_playbacks[entity_index] = pb
		}
		// Freeze mode re-anchors the playback every frame so a capture lands on
		// the same sampled pose regardless of the wall time to reach it.
		if t := skin_test_read(); SKIN_TEST_ACTIVE && t.freeze {
			skin_apply_test_playback(&pb, now)
			pb.play_rate = 1
			for b in 0 ..< SKIN_MAX_BLEND_CLIPS {
				if pb.weight[b] > 0 do pb.start[b] = now - t.freeze_time
			}
			gpu.skin_playbacks[entity_index] = pb
		}
		inst.play_rate = pb.play_rate
		inst.hidden_joints = pb.hidden_joints
		inst.look_at_count = 0
		if look_state, has_look := gpu.look_at_states[entity_index];
		   has_look && look_state.active && look_state.weight > 0 &&
		   int(instance.transform_index) < len(scene.transforms) &&
		   skin_index < u32(len(gpu.skin_sources)) &&
		   skin_index < u32(len(gpu.skin_model_clips)) {
			world := scene.transforms[instance.transform_index].world
			local_dir := look_at_model_direction(world, look_state.direction)
			resolved, rate := socket_resolve_slots(gpu, instance.entity, pb)
			overrides := look_at_compute_overrides(
				&gpu.skin_sources[skin_index],
				gpu.skin_model_clips[skin_index].clips[:],
				resolved[:],
				rate,
				now,
				int(inst.joint_count),
				local_dir,
				look_state.weight,
			)
			inst.look_at_count = overrides.count
			for i in 0 ..< int(overrides.count) {
				inst.look_at_joint[i] = overrides.joint[i]
				q := overrides.rotation[i]
				inst.look_at_rotation[i * 4 + 0] = q.x
				inst.look_at_rotation[i * 4 + 1] = q.y
				inst.look_at_rotation[i * 4 + 2] = q.z
				inst.look_at_rotation[i * 4 + 3] = q.w
			}
		}

		clip_count := gpu.skin_models[skin_index].clip_count
		if !SKIN_CLIP_LOG_DONE && clip_count > 0 {
			SKIN_CLIP_LOG_DONE = true
			fmt.printfln("[BF_GPU] skin clips: %d", clip_count)
			for i in 0 ..< clip_count {
				fmt.printfln(
					"[BF_GPU]   %d %q",
					i, gpu_skin_clip_name(gpu, skin_index, u32(i)),
				)
			}
		}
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
		if !SKIN_PACK_LOG_DONE && SKIN_TEST_ACTIVE {
			SKIN_PACK_LOG_DONE = true
			fmt.printfln(
				"[BF_GPU] skin pack: mode=%d count=%d rate=%.3f now=%.3f slot0=[c=%d w=%.3f s=%.3f] slot1=[c=%d w=%.3f s=%.3f]",
				pb.mode, inst.clip_count, inst.play_rate, now,
				inst.clip_index[0], inst.clip_weight[0], inst.clip_start[0],
				inst.clip_index[1], inst.clip_weight[1], inst.clip_start[1],
			)
		}
		// The GPU blend pass overwrites the packed slots for blend modes; the
		// direct slots above remain the fallback when the pass is unavailable.
		if pb.mode == ANIM_MODE_STATE {
			// Advance the CPU mirror so a socket resolves the same pose the
			// state pass writes. Reading it needs no GPU sync.
			gpu_anim_state_cpu_update(gpu, entity_index, pb, now)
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
				gpu_skin_clip_evict(gpu, &clip, backend)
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
	// has completed on *both* queues: the clip palette is filled and sampled by
	// the async compute passes, so the graphics timeline alone is not enough.
	has_timeline := backend.timeline_snapshot != nil
	completed_gfx, completed_compute: u64
	if has_timeline {
		_, _, completed_gfx, completed_compute = backend.timeline_snapshot()
	}
	write := 0
	for &retiring in gpu.retiring_skin_clip_buffers {
		ready: bool
		if has_timeline {
			ready = completed_gfx >= retiring.gfx_tag && completed_compute >= retiring.compute_tag
		} else {
			ready = gpu.skin_frame >= retiring.ready_frame
		}
		if ready {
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
gpu_skin_clip_evict :: proc(gpu: ^GPU_Scene, clip: ^Skin_Clip, backend: ^GPU_Backend) {
	if clip == nil do return
	clip.resident = false
	clip.frames = 0
	if clip.handle != Gpu_Buffer_Handle(0) {
		gfx_tag, compute_tag: u64
		if backend != nil && backend.timeline_snapshot != nil {
			gfx_tag, compute_tag, _, _ = backend.timeline_snapshot()
		}
		append(&gpu.retiring_skin_clip_buffers, Retiring_Skin_Buffer {
			handle      = clip.handle,
			gfx_tag     = gfx_tag,
			compute_tag = compute_tag,
			ready_frame = gpu.skin_frame + SKIN_CLIP_DESTROY_DELAY,
		})
		clip.handle = Gpu_Buffer_Handle(0)
	}
}
