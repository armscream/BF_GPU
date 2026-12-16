// Engine/src/Modules/BF_GPU/Animation_Service.odin
//
// Core animation service provider. BF_GPU owns per-entity skin playbacks, so it
// exposes direct clip playback (play, blend, seek, pause, rate) through
// Core.ANIMATION_SERVICE_NAME. Graph/pose/bone queries stay nil until the
// runtime animation graph assets land.

package BF_GPU

import "core:strings"
import Core "../../Core"
import ECS "../BF_ECS"

@(private)
animation_service_target :: proc(
	handle: Core.Entity_Handle,
) -> (gpu: ^GPU_Scene, entity: Entity, ok: bool) {
	if handle == Core.ENTITY_HANDLE_INVALID do return
	entity = entity_from_handle(handle)
	if entity == ECS.ENTITY_INVALID do return
	return &BF_GPU_STATE.module.gpu, entity, true
}

@(private)
anim_gpu_play_clip :: proc(
	gpu: ^GPU_Scene,
	entity: Entity,
	desc: ^Core.Animation_Playback_Desc,
) -> bool {
	if gpu == nil || desc == nil || len(desc.clip) == 0 do return false
	if gpu.skin_playbacks == nil do return false

	clip_index, found := gpu_entity_find_clip(gpu, entity, desc.clip)
	if !found do return false

	now := gpu_skin_now(gpu)
	speed := desc.speed > 0 ? desc.speed : 1
	start_time := max(desc.start_time, f32(0))
	start := now - start_time / speed
	previous := gpu_skin_playback_get(gpu, entity)
	gpu.skin_playbacks[u32(entity.ix)] = Skin_Playback {
		clip_index   = {clip_index, 0, 0, 0},
		weight       = {1, 0, 0, 0},
		start        = {start, start, start, start},
		play_rate    = speed,
		hidden_joint = previous.hidden_joint,
	}
	return true
}

@(private)
anim_gpu_blend_clips :: proc(
	gpu: ^GPU_Scene,
	entity: Entity,
	samples: [^]Core.Animation_Clip_Sample,
	count: u32,
	speed: f32,
) -> bool {
	if gpu == nil || samples == nil || count == 0 || count > u32(SKIN_MAX_BLEND_CLIPS) {
		return false
	}
	if gpu.skin_playbacks == nil do return false

	clips: [SKIN_MAX_BLEND_CLIPS]u32
	weights: [SKIN_MAX_BLEND_CLIPS]f32
	for i in 0 ..< int(count) {
		sample := samples[i]
		clip_index, found := gpu_entity_find_clip(gpu, entity, sample.clip)
		if !found do return false
		clips[i] = clip_index
		weights[i] = sample.weight
	}
	if !gpu_entity_blend_clips(gpu, entity, clips[:int(count)], weights[:int(count)]) do return false
	pb, found := gpu.skin_playbacks[u32(entity.ix)]
	if !found do return false
	pb.play_rate = speed > 0 ? speed : 1
	pb.paused_rate = 0
	gpu.skin_playbacks[u32(entity.ix)] = pb
	return true
}

@(private)
anim_gpu_set_time :: proc(gpu: ^GPU_Scene, entity: Entity, seconds: f32) -> bool {
	if gpu == nil || gpu.skin_playbacks == nil do return false
	pb := gpu_skin_playback_get(gpu, entity)
	rate := pb.play_rate
	if rate == 0 do rate = pb.paused_rate
	if rate == 0 do rate = 1
	start := gpu_skin_now(gpu) - max(seconds, f32(0)) / rate
	for i in 0 ..< SKIN_MAX_BLEND_CLIPS {
		if pb.weight[i] > 0 do pb.start[i] = start
	}
	gpu.skin_playbacks[u32(entity.ix)] = pb
	return true
}

@(private)
anim_gpu_pause :: proc(gpu: ^GPU_Scene, entity: Entity, paused: bool) -> bool {
	if gpu == nil || gpu.skin_playbacks == nil do return false
	pb := gpu_skin_playback_get(gpu, entity)
	if paused {
		if pb.play_rate > 0 {
			pb.paused_rate = pb.play_rate
			pb.play_rate = 0
		} else if pb.paused_rate <= 0 {
			pb.paused_rate = 1
		}
	} else if pb.play_rate == 0 {
		pb.play_rate = pb.paused_rate > 0 ? pb.paused_rate : 1
		pb.paused_rate = 0
	}
	gpu.skin_playbacks[u32(entity.ix)] = pb
	return true
}

@(private)
anim_gpu_set_speed :: proc(gpu: ^GPU_Scene, entity: Entity, speed: f32) -> bool {
	if gpu == nil || gpu.skin_playbacks == nil do return false
	pb := gpu_skin_playback_get(gpu, entity)
	if speed <= 0 {
		if pb.play_rate > 0 do pb.paused_rate = pb.play_rate
		pb.play_rate = 0
	} else {
		pb.play_rate = speed
		pb.paused_rate = 0
	}
	gpu.skin_playbacks[u32(entity.ix)] = pb
	return true
}

@(private)
animation_service_play_clip :: proc(
	instance: rawptr,
	handle: Core.Entity_Handle,
	desc: ^Core.Animation_Playback_Desc,
) -> bool {
	_ = instance
	gpu, entity, ok := animation_service_target(handle)
	if !ok do return false
	return anim_gpu_play_clip(gpu, entity, desc)
}

@(private)
animation_service_blend_clips :: proc(
	instance: rawptr,
	handle: Core.Entity_Handle,
	samples: [^]Core.Animation_Clip_Sample,
	count: u32,
	speed: f32,
) -> bool {
	_ = instance
	gpu, entity, ok := animation_service_target(handle)
	if !ok do return false
	return anim_gpu_blend_clips(gpu, entity, samples, count, speed)
}

@(private)
animation_service_set_time :: proc(
	instance: rawptr,
	handle: Core.Entity_Handle,
	seconds: f32,
) -> bool {
	_ = instance
	gpu, entity, ok := animation_service_target(handle)
	if !ok do return false
	return anim_gpu_set_time(gpu, entity, seconds)
}

@(private)
animation_service_pause :: proc(
	instance: rawptr,
	handle: Core.Entity_Handle,
	paused: bool,
) -> bool {
	_ = instance
	gpu, entity, ok := animation_service_target(handle)
	if !ok do return false
	return anim_gpu_pause(gpu, entity, paused)
}

@(private)
animation_service_set_speed :: proc(
	instance: rawptr,
	handle: Core.Entity_Handle,
	speed: f32,
) -> bool {
	_ = instance
	gpu, entity, ok := animation_service_target(handle)
	if !ok do return false
	return anim_gpu_set_speed(gpu, entity, speed)
}

@(private)
anim_gpu_set_hidden_bone :: proc(gpu: ^GPU_Scene, entity: Entity, bone: string) -> bool {
	if gpu == nil || gpu.skin_playbacks == nil do return false
	pb := gpu_skin_playback_get(gpu, entity)
	if len(bone) == 0 {
		pb.hidden_joint = SKIN_NO_HIDDEN_JOINT
		gpu.skin_playbacks[u32(entity.ix)] = pb
		return true
	}
	skin_index := gpu_entity_skin_model(gpu, entity)
	if skin_index == Gpu_SKIN_MODEL_ROOT || skin_index >= u32(len(gpu.skin_sources)) {
		return false
	}
	src := &gpu.skin_sources[skin_index]
	for name, i in src.joint_names {
		if strings.equal_fold(name, bone) {
			pb.hidden_joint = u32(i)
			gpu.skin_playbacks[u32(entity.ix)] = pb
			return true
		}
	}
	for alias, i in src.joint_aliases {
		if strings.equal_fold(alias, bone) {
			pb.hidden_joint = u32(i)
			gpu.skin_playbacks[u32(entity.ix)] = pb
			return true
		}
	}
	return false
}

@(private)
animation_service_set_hidden_bone :: proc(
	instance: rawptr,
	handle: Core.Entity_Handle,
	bone: string,
) -> bool {
	_ = instance
	gpu, entity, ok := animation_service_target(handle)
	if !ok do return false
	return anim_gpu_set_hidden_bone(gpu, entity, bone)
}

@(private)
destroy_animation_service :: proc(instance: rawptr) {
	if instance == nil do return
	free(cast(^Core.Animation_Service_ABI)instance, context.allocator)
}

@(private)
new_animation_service :: proc(allocator := context.allocator) -> ^Core.Animation_Service_ABI {
	svc := new(Core.Animation_Service_ABI, allocator)
	if svc == nil do return nil
	svc.instance = cast(rawptr)svc
	svc.destroy = destroy_animation_service
	svc.play_clip = animation_service_play_clip
	svc.set_time = animation_service_set_time
	svc.pause = animation_service_pause
	svc.set_speed = animation_service_set_speed
	svc.blend_clips = animation_service_blend_clips
	svc.set_hidden_bone = animation_service_set_hidden_bone
	return svc
}
