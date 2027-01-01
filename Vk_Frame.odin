package BF_GPU

import "core:fmt"
import "core:log"
import "core:os"
import "core:time"
import vk "vendor:vulkan"

Vulkan_Frame :: struct {
	command_pool:    vk.CommandPool,
	command_buffer:  vk.CommandBuffer,
	// Compute-queue command buffer for the frame's leading compute segment
	// (upload + culling + compaction). Zero without async compute or a separate
	// compute family.
	compute_command_pool:   vk.CommandPool,
	compute_command_buffer: vk.CommandBuffer,
	// WSI acquire semaphore; present uses render_finished per image.
	image_available: vk.Semaphore,
	// Graphics submission that last used this slot; 0 = never submitted.
	completion_value: u64,
	// Compute submission paired with completion_value; graphics waits on it.
	compute_completion_value: u64,
	// True once the BF_DAG GPU-completion node was released for this slot;
	// prevents double-signal across repeated polls.
	completion_signaled: bool,
}

// Non-blocking graphics timeline read; 0 means nothing completed / unavailable.
vulkan_graphics_timeline_counter :: proc() -> u64 {
	if !BF_GPU_STATE.vulkan.initialized do return 0
	if BF_GPU_STATE.vulkan.device == nil do return 0
	if BF_GPU_STATE.vulkan.graphics_timeline == cast(vk.Semaphore)0 do return 0

	counter: u64 = 0
	result := vk.GetSemaphoreCounterValue(BF_GPU_STATE.vulkan.device, BF_GPU_STATE.vulkan.graphics_timeline, &counter)
	if result != .SUCCESS {
		if !BF_GPU_STATE.vulkan.device_lost {
			log.errorf("[BF_GPU/Vulkan] vkGetSemaphoreCounterValue failed: %v", result)
		}
		vulkan_note_device_lost(result)
		return 0
	}
	return counter
}

// Reports whether the culling chain runs on the dedicated compute queue this
// session; anything missing falls back to the graphics path.
vulkan_async_compute_active :: proc() -> bool {
	if !BF_GPU_STATE.vulkan.async_compute_requested do return false
	if BF_GPU_STATE.vulkan.device == nil do return false
	if BF_GPU_STATE.vulkan.compute_timeline == cast(vk.Semaphore)0 do return false
	for &f in BF_GPU_STATE.vulkan.frames {
		if f.compute_command_buffer == {} do return false
	}
	return true
}

// Non-blocking compute timeline read; 0 means nothing completed / no compute path.
vulkan_compute_timeline_counter :: proc() -> u64 {
	if !BF_GPU_STATE.vulkan.initialized do return 0
	if BF_GPU_STATE.vulkan.device == nil do return 0
	if BF_GPU_STATE.vulkan.compute_timeline == cast(vk.Semaphore)0 do return 0

	counter: u64 = 0
	result := vk.GetSemaphoreCounterValue(BF_GPU_STATE.vulkan.device, BF_GPU_STATE.vulkan.compute_timeline, &counter)
	if result != .SUCCESS {
		if !BF_GPU_STATE.vulkan.device_lost {
			log.errorf("[BF_GPU/Vulkan] compute vkGetSemaphoreCounterValue failed: %v", result)
		}
		vulkan_note_device_lost(result)
		return 0
	}
	return counter
}

// Fires the GPU-completion node and reaps per-completion garbage for slots
// whose completion_value was reached. Returns the number newly signaled.
process_completion_signals :: proc(current_counter: u64) -> int {
	signaled := 0
	for &f in BF_GPU_STATE.vulkan.frames {
		if f.completion_value == 0 do continue
		if f.completion_signaled do continue
		if current_counter < f.completion_value do continue

		// Mark BEFORE the signal: the flag is the canonical dedup guarantee if
		// the signal ever re-enters the poll path.
		f.completion_signaled = true
		gpu_completion_signal()
		// Reap anything tagged <= this completion value before the next submit
		// so VMA allocations return promptly.
		vulkan_collect_garbage(f.completion_value)
		signaled += 1
	}
	return signaled
}

// Non-blocking completion point: releases the BF_DAG node for reached slots.
vulkan_poll_graphics_completion :: proc() -> int {
	if !BF_GPU_STATE.vulkan.initialized do return 0
	counter := vulkan_graphics_timeline_counter()
	signaled := process_completion_signals(counter)

	diag_record_timeline_values(
		BF_GPU_STATE.vulkan.graphics_timeline_value,
		counter,
		BF_GPU_STATE.vulkan.transfer_timeline_value,
		vulkan_asset_transfer_counter(),
		BF_GPU_STATE.vulkan.compute_timeline_value,
		vulkan_compute_timeline_counter(),
		vulkan_async_compute_active(),
	)

	submitted, signaled_slots, completed_slots: u32
	oldest: u64
	for &f in BF_GPU_STATE.vulkan.frames {
		if f.completion_value == 0 do continue
		submitted += 1
		if f.completion_signaled do signaled_slots += 1
		if f.completion_value <= counter do completed_slots += 1
		if !f.completion_signaled && (oldest == 0 || f.completion_value < oldest) {
			oldest = f.completion_value
		}
	}
	diag_record_frames_completed(
		BF_GPU_STATE.module.frame_ctx.frame_idx,
		submitted,
		signaled_slots,
		completed_slots,
		oldest,
	)
	return signaled
}

// Final sweep from vulkan_shutdown (after vkDeviceWaitIdle) for pending slots.
vulkan_flush_pending_completion_signals :: proc() -> int {
	if !BF_GPU_STATE.vulkan.initialized do return 0
	counter := vulkan_graphics_timeline_counter()
	return process_completion_signals(counter)
}


@(private)
VKPROF: bool
@(private)
VKPROF_INIT: bool

@(private)
vkprof_on :: proc() -> bool {
	if !VKPROF_INIT {
		VKPROF_INIT = true
		VKPROF = len(os.get_env_alloc("BF_GPU_VKPROF", context.temp_allocator)) > 0
	}
	return VKPROF
}

// Reports whether the device was lost and rendering has been stopped.
vulkan_device_lost :: proc() -> bool {
	return BF_GPU_STATE.vulkan.device_lost
}

// Latches device loss once; a lost device never recovers, so keep the error
// single-shot and let the caller request shutdown instead of retrying waits.
@(private)
vulkan_note_device_lost :: proc(result: vk.Result) {
	if result != .ERROR_DEVICE_LOST do return
	if BF_GPU_STATE.vulkan.device_lost do return
	BF_GPU_STATE.vulkan.device_lost = true
	log.errorf("[BF_GPU/Vulkan] GPU device lost (%v); stopping rendering", result)
}

// Records the abort stage and returns false; the DAG worker has no logger, so
// callers report the label via printfln.
@(private)
vulkan_frame_fail :: proc(stage: cstring) -> bool {
	BF_GPU_STATE.vulkan.last_record_fail = stage
	return false
}

// Records a non-zero vk.Result alongside the stage.
@(private)
vulkan_frame_fail_code :: proc(stage: cstring, code: i32) -> bool {
	BF_GPU_STATE.vulkan.last_record_fail = stage
	BF_GPU_STATE.vulkan.last_record_fail_code = code
	return false
}

// Stage recorded by the most recent failed record_frame, or nil on success.
vulkan_last_record_fail :: proc() -> cstring {
	return BF_GPU_STATE.vulkan.last_record_fail
}

// vk.Result stored by the most recent failed record_frame (0 if none).
vulkan_last_record_fail_code :: proc() -> i32 {
	return BF_GPU_STATE.vulkan.last_record_fail_code
}

// Presentation-pressure counters for the diagnostics dump.
vulkan_acquire_skip_count :: proc() -> u64 {
	return BF_GPU_STATE.vulkan.acquire_skip_count
}
vulkan_swapchain_recreate_count :: proc() -> u64 {
	return BF_GPU_STATE.vulkan.swapchain_recreate_count
}

vulkan_frame :: proc(gpu: ^GPU_Scene, ctx: ^Frame_Context_State) -> bool {
	if !BF_GPU_STATE.vulkan.initialized do return vulkan_frame_fail("not-initialized")
	if BF_GPU_STATE.vulkan.device_lost do return vulkan_frame_fail("device-lost")
	BF_GPU_STATE.vulkan.last_record_fail = nil
	BF_GPU_STATE.vulkan.last_record_fail_code = 0

	prof := vkprof_on()
	p0, p1, p2, p3, p4, p5, p6, p7, p8: time.Tick
	if prof {
		p0 = time.tick_now()
		p1 = p0; p2 = p0; p3 = p0; p4 = p0; p5 = p0; p6 = p0; p7 = p0; p8 = p0
	}
	// CPU split folded into the diagnostics ring on successful submits.
	frame_idx := BF_GPU_STATE.module.frame_ctx.frame_idx
	acquire_ns, record_ns, end_cmd_ns, queue_submit_ns, present_ns: u64
	ms :: proc(a, b: time.Tick) -> f64 {
		return f64(time.duration_nanoseconds(time.tick_diff(a, b))) / 1.0e6
	}

	// Poll every slot first so a slot finished mid-frame signals promptly.
	vulkan_poll_graphics_completion()
	if prof do p1 = time.tick_now()

	// Retire torn-out panel submissions before touching the shared UI atlas.
	gpu_ui_targets_wait()

	frame := &BF_GPU_STATE.vulkan.frames[BF_GPU_STATE.vulkan.frame_index]

	// The slot's command buffer / acquire semaphore cannot be reused until its
	// previous graphics submission completed.
	wait_ns: u64 = 0
	if frame.completion_value > 0 {
		wait_begin := time.tick_now()
		if !vulkan_wait_graphics_timeline(frame.completion_value) do return vulkan_frame_fail("gpu-timeline-wait")
		wait_ns = u64(time.duration_nanoseconds(time.tick_since(wait_begin)))
	}
	// A failed frame after vulkan_submit_compute can leave compute work pending;
	// wait before the reset below reuses the compute command buffer.
	if frame.compute_completion_value > 0 {
		if !vulkan_wait_compute_timeline(frame.compute_completion_value) do return vulkan_frame_fail("compute-timeline-wait")
	}
	if render_probe_enabled() && wait_ns > 20_000_000 {
		fmt.printfln("[PROBE]   slotwait f=%d val=%d wait=%.2fms",
			BF_GPU_STATE.module.frame_ctx.frame_idx, frame.completion_value,
			f64(wait_ns) / 1.0e6)
	}
	diag_take_gpu_wait_ns(BF_GPU_STATE.module.frame_ctx.frame_idx, wait_ns)
	if prof do p2 = time.tick_now()

	// The wait proved this slot's previous submission completed, so its query
	// results are readable now.
	vulkan_diag_collect_timestamps(BF_GPU_STATE.module.frame_ctx.frame_idx)

	// Latch this frame's Morton path before any pass reads vulkan_morton_active().
	vulkan_morton_autotune_begin_frame(BF_GPU_STATE.module.frame_ctx.frame_idx)

	// Previous submission is complete, so the host-visible counters hold final numbers.
	vulkan_culling_stats_sample(int(BF_GPU_STATE.vulkan.frame_index))
	vulkan_compact_count_sample(int(BF_GPU_STATE.vulkan.frame_index))

	// Virtual-texture streaming consumes the completed slot's feedback; pumping
	// waits until after acquire so a skipped frame claims no pages.
	if vulkan_vt_stream_initialized() {
		vulkan_vt_stream_sample(int(BF_GPU_STATE.vulkan.frame_index))
	}

	// Reclaim staging buffers whose async transfer completed.
	vulkan_collect_asset_staging()

	// Reset the upload ring slot; the timeline wait proved the GPU consumed it.
	vulkan_upload_ring_reset_slot(u32(BF_GPU_STATE.vulkan.frame_index))
	vulkan_param_scratch_reset_slot(u32(BF_GPU_STATE.vulkan.frame_index))

	// Slow-path diagnostics: rate-limited internally.
	diag_maybe_tick(BF_GPU_STATE.module.frame_ctx.frame_idx)
	if prof do p3 = time.tick_now()

	acquire_begin := time.tick_now()
	window := window_get_handle()
	swap_extent := BF_GPU_STATE.vulkan.swapchain.extent
	if window_resize_pending() ||
	   (window.width > 0 && window.height > 0 &&
	    (swap_extent.width != window.width || swap_extent.height != window.height)) {
		// A resize can fail transiently (minimised / mid-drag); retry next frame.
		// On success keep going so the new swapchain presents this frame; returning
		// early starves presentation while the user drags the window border.
		if !vulkan_recreate_swapchain() {
			BF_GPU_STATE.module.frame_skipped = true
			return true
		}
	}
	vulkan_sync_extent_targets()
	image_index: u32
	acquire_result: vk.Result = .SUCCESS
	if render_probe_no_present() {
		// Explicit no-present probe: render without WSI acquire/present (profiling only).
		if BF_GPU_STATE.vulkan.swapchain.image_count > 0 {
			image_index = u32(BF_GPU_STATE.vulkan.frame_index) % BF_GPU_STATE.vulkan.swapchain.image_count
		}
	} else {
		image_index, acquire_result = vulkan_acquire_next_image(frame)
	}
	if acquire_result == .ERROR_OUT_OF_DATE_KHR {
		if !vulkan_recreate_swapchain() do return vulkan_frame_fail_code("acquire-out-of-date-recreate", i32(acquire_result))
		vulkan_sync_extent_targets()
		image_index, acquire_result = vulkan_acquire_next_image(frame)
		if acquire_result == .ERROR_OUT_OF_DATE_KHR {
			BF_GPU_STATE.module.frame_skipped = true
			return true
		}
	}
	if acquire_result == .TIMEOUT || acquire_result == .NOT_READY {
		// No image available yet (busy / presenting / minimised). Some drivers
		// (Intel UHD on Windows) return NOT_READY instead of TIMEOUT; skip without
		// failing the graph. Popup panels still get their frame. Mark the frame
		// skipped so diagnostics and the title FPS do not count it as presented.
		BF_GPU_STATE.vulkan.acquire_skip_count += 1
		BF_GPU_STATE.module.frame_skipped = true
		gpu_ui_present_targets()
		return true
	}

	if acquire_result != .SUCCESS && acquire_result != .SUBOPTIMAL_KHR {
		vulkan_note_device_lost(acquire_result)
		log.errorf("[BF_GPU/Vulkan] vkAcquireNextImageKHR failed: %v", acquire_result)
		return vulkan_frame_fail_code("acquire", i32(acquire_result))
	}
	acquire_ns = u64(time.duration_nanoseconds(time.tick_since(acquire_begin)))
	if prof do p4 = time.tick_now()

	// Virtual-texture streaming: bind this frame's pages and stage tile copies
	// now that acquire succeeded.
	if vulkan_vt_stream_initialized() {
		vulkan_vt_stream_pump()
	}

	// Swap this slot's buffers in and refresh the address mirror before recording,
	// so this frame writes its own buffers instead of ones the previous frame reads.
	if ctx != nil {
		frame_context_swap_slot_buffers(ctx)
		vulkan_upload_swap_slot_cursors()
		refresh_frame_addresses(ctx)
		// The one-shot parity readback stages its host buffer before recording starts.
		readback_prepare(gpu, ctx)
	}

	// Scope targets must exist before the post static sets are written.

	// Updating a bound descriptor set during recording invalidates the command
	// buffer, so refresh static sets first.
	if vulkan_traditional_initialized() {
		vulkan_traditional_prepare_frame_sets(int(BF_GPU_STATE.vulkan.frame_index))
	}

	// Dirty UI atlas pages upload via a one-shot command buffer before recording.
	preview_render_prepare_frame()
	vulkan_ui_prepare_frame()

	record_begin := time.tick_now()
	if !vulkan_begin_command_buffer(frame.command_buffer) do return vulkan_frame_fail("begin-graphics-cmd")

	// Async compute: leading compute segment (upload + culling + compaction). Its
	// previous submission completed because the graphics submit that waited on it did.
	compute_cmd: vk.CommandBuffer
	if vulkan_async_compute_active() {
		if vulkan_begin_command_buffer(frame.compute_command_buffer) {
			compute_cmd = frame.compute_command_buffer
		} else {
			log.warn("[BF_GPU/Vulkan] compute command buffer begin failed; recording culling on graphics")
		}
	}

	// The recorder owns pass order, debug labels/timestamps and frame-level
	// synchronization edges; pass bodies record their own sub-pass transitions.
	vulkan_anim_begin_frame()
	frame_recorder_begin(&FRAME_RECORDER, frame.command_buffer, frame, ctx, gpu, image_index, compute_cmd)

	// Per-frame Render_Scene -> GPU upload, recorded before culling so its
	// barriers serialise the dispatch against host data.
	if gpu != nil && ctx != nil {
		if !frame_recorder_add_pass(&FRAME_RECORDER, render_pass_upload(ctx)) do return false
	}

	// Per-plant foliage wind inputs: must land before the prepass, shadow and
	// main geometry vertex stages read them.
	if !SCENE_HIDDEN && gpu != nil && ctx != nil && vulkan_foliage_wind_initialized() {
		if !frame_recorder_add_pass(&FRAME_RECORDER, render_pass_foliage_wind(ctx)) do return false
	}

	// GPU Morton clustering (optional). Gate on static config, not the current
	// transform count: upload changes that count inside the pass bodies.
	if !SCENE_HIDDEN && gpu != nil && ctx != nil && !gpu.cpu_visibility &&
	   vulkan_culling_initialized() && vulkan_morton_enabled() {
		if !frame_recorder_add_pass(&FRAME_RECORDER, render_pass_morton(ctx)) do return false
	}

	// Animation / skinning / particles resolve into the leading compute segment:
	// the depth prepass samples skinned vertices, so palettes must be ready first.
	if !SCENE_HIDDEN && gpu != nil && ctx != nil && len(gpu.skin_models) > 0 && vulkan_anim_initialized() {
		if !frame_recorder_add_pass(&FRAME_RECORDER, render_pass_anim_blend(ctx)) do return false
	}
	if !SCENE_HIDDEN && gpu != nil && ctx != nil && len(gpu.anim_graphs) > 0 && vulkan_anim_sm_initialized() {
		if !frame_recorder_add_pass(&FRAME_RECORDER, render_pass_anim_state(ctx)) do return false
	}
	if !SCENE_HIDDEN && gpu != nil && ctx != nil && gpu.rig_instance_count > 0 && vulkan_rig_initialized() {
		if !frame_recorder_add_pass(&FRAME_RECORDER, render_pass_rig_pose(ctx)) do return false
	}
	if !SCENE_HIDDEN && gpu != nil && ctx != nil && len(gpu.skin_models) > 0 && vulkan_skin_initialized() {
		if !frame_recorder_add_pass(&FRAME_RECORDER, render_pass_skin(ctx)) do return false
	}
	if !SCENE_HIDDEN && gpu != nil && ctx != nil && len(gpu.particle_emitters) > 0 && vulkan_particles_initialized() {
		if !frame_recorder_add_pass(&FRAME_RECORDER, render_pass_particles(ctx)) do return false
	}

	// CullingBounds freeze: pin the culling camera so the culled set stays put.
	// The first frozen frame copies its pyramid into every slot; later frozen
	// frames cull against that pinned pyramid.
	frozen_cull := !SCENE_HIDDEN && gpu != nil && ctx != nil && renderer_get_culling_debug_frozen()
	frozen_build := frozen_cull && vulkan_hiz_frozen_build_pending()

	// Hi-Z depth prepass: render opaque depth with occlusion off, rebuild the
	// pyramid from current-frame depth, then cull with occlusion on.
	hzb_prepass := (!frozen_cull || frozen_build) && !SCENE_HIDDEN && gpu != nil && ctx != nil &&
		vulkan_traditional_hzb_prepass_available()

	// Record one complete cull -> shadow -> geometry -> post chain per split
	// pane. Panes share the uploaded scene and post targets, and their synthetic
	// cameras live in the GPU camera pool; the ViewPane pass patches the shared
	// frame context and clip rect before each pane's passes run.
	multi_pane := !SCENE_HIDDEN && gpu != nil && ctx != nil && view_panes_frame_count() > 0
	if multi_pane {
		// Panes share the base frame context; HZB temporal validity and the
		// occlusion flags are computed once against the focused camera, so split
		// frames run without occlusion culling instead of mixing viewpoints.
		pane_hzb_prepass := hzb_prepass && !multi_pane
		view_panes_frame_begin(ctx)
		for pane_index in 0 ..< view_panes_frame_count() {
			if !frame_recorder_add_pass(&FRAME_RECORDER, render_pass_view_begin(pane_index)) do return false
			if vulkan_culling_initialized() {
				if !frame_recorder_add_pass(&FRAME_RECORDER, render_pass_culling(ctx, pane_hzb_prepass)) do return false
			}
			if !gpu.cpu_visibility && vulkan_compaction_initialized() {
				if !frame_recorder_add_pass(&FRAME_RECORDER, render_pass_compaction(ctx)) do return false
			}
			if pane_hzb_prepass {
				if !frame_recorder_add_pass(&FRAME_RECORDER, render_pass_depth_prepass(ctx)) do return false
				if !frame_recorder_add_pass(&FRAME_RECORDER, render_pass_hiz(ctx)) do return false
				if vulkan_culling_initialized() {
					if !frame_recorder_add_pass(&FRAME_RECORDER, render_pass_culling(ctx, false)) do return false
				}
				if !gpu.cpu_visibility && vulkan_compaction_initialized() {
					if !frame_recorder_add_pass(&FRAME_RECORDER, render_pass_compaction(ctx)) do return false
				}
			}
			if vulkan_traditional_geometry_ready() && !render_probe_skip_shadow() {
				if !frame_recorder_add_pass(&FRAME_RECORDER, render_pass_shadow(ctx)) do return false
			}
			if BF_GPU_STATE.module.light_tiles && vulkan_light_culling_initialized() &&
			   ctx.frame_ctx.forward_plus_full_pool == 0 {
				if !frame_recorder_add_pass(&FRAME_RECORDER, render_pass_light_culling(ctx)) do return false
			}
			if vulkan_traditional_initialized() {
				if !frame_recorder_add_pass(&FRAME_RECORDER, render_pass_traditional(ctx, image_index)) do return false
			}
			if vulkan_post_chain_initialized() {
				if !frame_recorder_add_pass(&FRAME_RECORDER, post_chain_pass_decl(ctx, image_index)) do return false
			}
			if pane_hzb_prepass && !frozen_cull && !gpu.cpu_visibility && vulkan_hiz_initialized() {
				if !frame_recorder_add_pass(&FRAME_RECORDER, render_pass_hiz(ctx)) do return false
			}
		}
		if !frame_recorder_add_pass(&FRAME_RECORDER, render_pass_view_end()) do return false
	} else {
		// First culling pass: with the prepass it disables occlusion for the prepass
		// list; otherwise it is the final cull. Frozen frames use the pinned pyramid.
		if !SCENE_HIDDEN && gpu != nil && ctx != nil && vulkan_culling_initialized() {
			if !frame_recorder_add_pass(&FRAME_RECORDER, render_pass_culling(ctx, hzb_prepass)) do return false
		}

		// Draw compaction: dense list for the indirect-count draws. Skipped on CPU visibility.
		if !SCENE_HIDDEN && gpu != nil && ctx != nil && !gpu.cpu_visibility && vulkan_compaction_initialized() {
			if !frame_recorder_add_pass(&FRAME_RECORDER, render_pass_compaction(ctx)) do return false
		}

		if hzb_prepass {
			if !frame_recorder_add_pass(&FRAME_RECORDER, render_pass_depth_prepass(ctx)) do return false
			if !frame_recorder_add_pass(&FRAME_RECORDER, render_pass_hiz(ctx)) do return false
			// Re-cull against the freshly built pyramid for the shading draws.
			if vulkan_culling_initialized() {
				if !frame_recorder_add_pass(&FRAME_RECORDER, render_pass_culling(ctx, false)) do return false
			}
			if !gpu.cpu_visibility && vulkan_compaction_initialized() {
				if !frame_recorder_add_pass(&FRAME_RECORDER, render_pass_compaction(ctx)) do return false
			}
		}

		// Directional shadow map; skipped while the traditional geometry target is not ready.
		if vulkan_traditional_geometry_ready() && !render_probe_skip_shadow() {
			if !frame_recorder_add_pass(&FRAME_RECORDER, render_pass_shadow(ctx)) do return false
		}

		// Forward+ light culling: one workgroup per 16x16 tile; must run before
		// shading. BF_GPU_LIGHT_TILES=0 skips it for A/B testing, and the tiny-light
		// full-pool path skips it in favour of scanning the small pools in shaders.
		if !SCENE_HIDDEN && gpu != nil && ctx != nil && BF_GPU_STATE.module.light_tiles &&
		   vulkan_light_culling_initialized() && ctx.frame_ctx.forward_plus_full_pool == 0 {
			if !frame_recorder_add_pass(&FRAME_RECORDER, render_pass_light_culling(ctx)) do return false
		}

		// Traditional indirect rendering + sky / bloom / composite chain.
		if vulkan_traditional_initialized() {
			if !frame_recorder_add_pass(&FRAME_RECORDER, render_pass_traditional(ctx, image_index)) do return false
		}

		// Extension scene passes (secondary views, thermal G-buffer, etc.) run
		// after the main geometry and before the post chain samples them.
		if !SCENE_HIDDEN && gpu != nil && ctx != nil {
			if !frame_recorder_add_pass(&FRAME_RECORDER, render_pass_extension_scene(ctx, image_index)) do return false
		}
		// Post chain: exposure / AO / bloom / composite / FXAA.
		if !SCENE_HIDDEN && gpu != nil && ctx != nil && vulkan_post_chain_initialized() {
			if !frame_recorder_add_pass(&FRAME_RECORDER, post_chain_pass_decl(ctx, image_index)) do return false
		}

		// Hi-Z end-of-frame rebuild: only the fallback path (MSAA / mesh shaders /
		// prepass disabled) still builds next frame's pyramid here.
		if !hzb_prepass && !frozen_cull && !SCENE_HIDDEN && gpu != nil && !gpu.cpu_visibility && vulkan_hiz_initialized() {
			if !frame_recorder_add_pass(&FRAME_RECORDER, render_pass_hiz(ctx)) do return false
		}

		// Meshlet (task + mesh shader) pass when BF_GPU_Mesh is attached and supported.
		if !SCENE_HIDDEN && vulkan_meshlet_initialized() {
			if !frame_recorder_add_pass(&FRAME_RECORDER, render_pass_meshlet(ctx, image_index)) do return false
		}
	}

	// Preview viewports draw independently of the map scene and swapchain; run
	// before the UI overlay so embedded panels sample this frame's target.
	if !frame_recorder_add_pass(&FRAME_RECORDER, render_pass_preview()) do return false

	// Retained UI overlay, last frame pass: blends on top before present. The post
	// chain folds it into the composite when it writes the swapchain directly.
	if gpu_ui_frame_drawable() {
		if !frame_recorder_add_pass(&FRAME_RECORDER, render_pass_ui(ctx, image_index)) do return false
	}

	if !frame_recorder_execute(&FRAME_RECORDER) {
		stage: cstring = "execute-pass"
		if FRAME_RECORDER.failed != nil do stage = FRAME_RECORDER.failed
		return vulkan_frame_fail(stage)
	}
	record_ns += u64(time.duration_nanoseconds(time.tick_since(record_begin)))

	// Close the compute command buffer and hand it to the compute queue before the
	// graphics submission, which waits on compute_timeline.
	compute_wait: u64 = 0
	if compute_cmd != {} {
		compute_used := frame_recorder_compute_used(&FRAME_RECORDER)
		compute_end_begin := time.tick_now()
		if !vulkan_end_command_buffer(compute_cmd) do return vulkan_frame_fail("end-compute-cmd")
		record_ns += u64(time.duration_nanoseconds(time.tick_since(compute_end_begin)))
		if compute_used {
			compute_submit_begin := time.tick_now()
			if !vulkan_submit_compute(frame) do return vulkan_frame_fail("submit-compute")
			queue_submit_ns += u64(time.duration_nanoseconds(time.tick_since(compute_submit_begin)))
			compute_wait = frame.compute_completion_value
		}
	}

	post_record_begin := time.tick_now()
	// One-shot capture readback: settle condition sampled after the in-frame passes
	// so it matches the historical post-recording sample.
	capture_fire := false
	if capture_enabled() {
		capture_fire = capture_should_fire()
		if capture_fire {
			if !frame_recorder_add_pass(&FRAME_RECORDER, render_pass_capture(image_index)) do return false
		}
	}

	// Parity readback: a post pass so copies do not affect the frame's measured work.
	if readback_armed() {
		if !frame_recorder_add_pass(&FRAME_RECORDER, render_pass_readback()) do return false
	}

	if !frame_recorder_end(&FRAME_RECORDER) {
		stage: cstring = "recorder-end"
		if FRAME_RECORDER.failed != nil do stage = FRAME_RECORDER.failed
		return vulkan_frame_fail(stage)
	}
	record_ns += u64(time.duration_nanoseconds(time.tick_since(post_record_begin)))
	diag_record_record_passes(&FRAME_RECORDER)
	if prof do p5 = time.tick_now()

	end_begin := time.tick_now()
	if !vulkan_end_command_buffer(frame.command_buffer) do return vulkan_frame_fail("end-graphics-cmd")
	end_cmd_ns += u64(time.duration_nanoseconds(time.tick_since(end_begin)))
	if prof do p6 = time.tick_now()
	submit_begin := time.tick_now()
	if !vulkan_submit_graphics(frame, image_index, compute_wait) do return vulkan_frame_fail("submit-graphics")
	queue_submit_ns += u64(time.duration_nanoseconds(time.tick_since(submit_begin)))
	if prof do p7 = time.tick_now()

	// Write the parity readback before the capture path can exit the process.
	if readback_armed() {
		readback_finish(frame.completion_value)
	}

	if capture_enabled() {
		// Second sample keeps the historical settle-counter cadence.
		_ = capture_should_fire()
		if capture_fire {
			// capture_finish writes the PNG and exits; the acquired image is not
			// presented on this final frame.
			capture_finish(frame.completion_value)
		}

		// Present diagnostic frames so the acquired image is released; skipping this
		// made the next acquire reuse an unpresented image (validation failure).
		if !render_probe_no_present() {
			capture_present_begin := time.tick_now()
			present_result := vulkan_present(image_index)
			present_ns = u64(time.duration_nanoseconds(time.tick_since(capture_present_begin)))
			if present_result == .ERROR_OUT_OF_DATE_KHR || present_result == .SUBOPTIMAL_KHR {
				if !vulkan_recreate_swapchain() do return vulkan_frame_fail("capture-recreate")
			} else if present_result != .SUCCESS {
				vulkan_note_device_lost(present_result)
				log.errorf("[BF_GPU/Vulkan] capture present failed: %v", present_result)
				return vulkan_frame_fail("capture-present")
			}
		}
		diag_record_frame_split(frame_idx, acquire_ns, record_ns, end_cmd_ns, queue_submit_ns, present_ns)

		// Advance the frame slot in capture too, or timestamp queries write the
		// same slot every frame and GPU per-pass timings read zero.
		BF_GPU_STATE.vulkan.frame_index = (BF_GPU_STATE.vulkan.frame_index + 1) % MAX_FRAMES_IN_FLIGHT
		return true
	}


	present_begin := time.tick_now()
	present_result := vk.Result.SUCCESS
	if !render_probe_no_present() {
		present_result = vulkan_present(image_index)
	}
	present_ms := time.duration_milliseconds(time.tick_since(present_begin))
	if render_probe_enabled() && present_ms > 20.0 {
		fmt.printfln("[PROBE]   present f=%d %.2fms",
			BF_GPU_STATE.module.frame_ctx.frame_idx, present_ms)
	}
	if present_ms > 100 {
		log.warnf("[BF_GPU/Vulkan] present blocked for %.1f ms", present_ms)
	}
	if present_result == .ERROR_OUT_OF_DATE_KHR || present_result == .SUBOPTIMAL_KHR {
		if !vulkan_recreate_swapchain() do return vulkan_frame_fail("present-recreate")
	} else if present_result != .SUCCESS {
		vulkan_note_device_lost(present_result)
		log.errorf("[BF_GPU/Vulkan] vQueuePresentKHR failed: %v", present_result)
		return vulkan_frame_fail("present")
	}

	// Torn-out panel windows are separate swapchains; present them after the main frame.
	gpu_ui_present_targets()
	present_ns = u64(time.duration_nanoseconds(time.tick_since(present_begin)))
	diag_record_frame_split(frame_idx, acquire_ns, record_ns, end_cmd_ns, queue_submit_ns, present_ns)

	BF_GPU_STATE.vulkan.frame_index = (BF_GPU_STATE.vulkan.frame_index + 1) % MAX_FRAMES_IN_FLIGHT
	if prof {
		p8 = time.tick_now()
		fmt.eprintfln("[VKPROF] f=%d poll=%.2f slotwait=%.2f diag=%.2f acquire=%.2f record=%.2f end=%.2f submit=%.2f present=%.2f total=%.2f",
			BF_GPU_STATE.module.frame_ctx.frame_idx,
			ms(p0, p1), ms(p1, p2), ms(p2, p3), ms(p3, p4), ms(p4, p5), ms(p5, p6), ms(p6, p7), ms(p7, p8), ms(p0, p8))
	}

	return true
}
// Submits the frame's leading compute segment (upload + culling + Morton +
// compaction) on the dedicated compute queue. Signals compute_timeline so the
// graphics submission that follows orders itself behind it; successive compute
// submissions are implicitly ordered on their queue.
vulkan_submit_compute :: proc(frame: ^Vulkan_Frame) -> bool {
	if frame == nil || frame.compute_command_buffer == {} do return false
	if BF_GPU_STATE.vulkan.device == nil || BF_GPU_STATE.vulkan.compute_queue == {} do return false
	if BF_GPU_STATE.vulkan.compute_timeline == cast(vk.Semaphore)0 do return false

	BF_GPU_STATE.vulkan.compute_timeline_value += 1
	signal_value := BF_GPU_STATE.vulkan.compute_timeline_value

	wait_semaphores: [4]vk.Semaphore
	wait_stages: [4]vk.PipelineStageFlags2
	wait_values: [4]u64
	wait_count: u32 = 0
	// Serialise behind the previous graphics submission: per-slot buffers are
	// single-buffered, so compute upload/culling of frame N must not overwrite
	// buffers frame N-1's graphics submission still reads. Graphics N waits
	// compute N, making the queues strictly ordered without a host stall.
	if BF_GPU_STATE.vulkan.graphics_timeline != cast(vk.Semaphore)0 && BF_GPU_STATE.vulkan.graphics_timeline_value > 0 {
		wait_semaphores[wait_count] = BF_GPU_STATE.vulkan.graphics_timeline
		wait_stages[wait_count] = {.COMPUTE_SHADER, .TRANSFER}
		wait_values[wait_count] = BF_GPU_STATE.vulkan.graphics_timeline_value
		wait_count += 1
	}
	if BF_GPU_STATE.vulkan.dedicated_transfer_queue_available &&
	   BF_GPU_STATE.vulkan.transfer_timeline != cast(vk.Semaphore)0 &&
	   !render_probe_no_transfer_wait() {
		wait_semaphores[wait_count] = BF_GPU_STATE.vulkan.transfer_timeline
		wait_stages[wait_count] = {.COMPUTE_SHADER}
		wait_values[wait_count] = BF_GPU_STATE.vulkan.transfer_timeline_value
		wait_count += 1
	}
	// The state pass reads/writes the carried runtime-state buffer; order behind
	// the previous compute submission so its writes are visible.
	if VULKAN_ANIM_SM_PENDING && BF_GPU_STATE.vulkan.compute_timeline_value > 1 {
		wait_semaphores[wait_count] = BF_GPU_STATE.vulkan.compute_timeline
		wait_stages[wait_count] = {.TRANSFER, .COMPUTE_SHADER}
		wait_values[wait_count] = BF_GPU_STATE.vulkan.compute_timeline_value - 1
		wait_count += 1
	}
	// The upload pass copies to pages the batched vkQueueBindSparse just bound;
	// wait on its timeline instead of stalling the host on a fence.
	bind_sem, bind_value := vulkan_vt_bind_wait()
	if bind_value > 0 && bind_sem != {} {
		wait_semaphores[wait_count] = bind_sem
		wait_stages[wait_count] = {.TRANSFER, .COMPUTE_SHADER}
		wait_values[wait_count] = bind_value
		wait_count += 1
	}

	wait_infos: [4]vk.SemaphoreSubmitInfo
	for i in 0 ..< wait_count {
		wait_infos[i] = vk.SemaphoreSubmitInfo {
			sType     = .SEMAPHORE_SUBMIT_INFO,
			semaphore = wait_semaphores[i],
			value     = wait_values[i],
			stageMask = wait_stages[i],
		}
	}
	signal_info := [1]vk.SemaphoreSubmitInfo {
		{
			sType     = .SEMAPHORE_SUBMIT_INFO,
			semaphore = BF_GPU_STATE.vulkan.compute_timeline,
			value     = signal_value,
			stageMask = {.ALL_COMMANDS},
		},
	}
	cmd_info := [1]vk.CommandBufferSubmitInfo {
		{
			sType         = .COMMAND_BUFFER_SUBMIT_INFO,
			commandBuffer = frame.compute_command_buffer,
		},
	}
	submit_info := vk.SubmitInfo2 {
		sType                    = .SUBMIT_INFO_2,
		waitSemaphoreInfoCount   = wait_count,
		pWaitSemaphoreInfos      = &wait_infos[0] if wait_count > 0 else nil,
		commandBufferInfoCount   = 1,
		pCommandBufferInfos      = &cmd_info[0],
		signalSemaphoreInfoCount = 1,
		pSignalSemaphoreInfos    = &signal_info[0],
	}
	result := vk.QueueSubmit2(BF_GPU_STATE.vulkan.compute_queue, 1, &submit_info, {})
	if result != .SUCCESS {
		vulkan_note_device_lost(result)
		log.errorf("[BF_GPU/Vulkan] compute vkQueueSubmit2 failed: %v", result)
		BF_GPU_STATE.vulkan.compute_timeline_value -= 1
		BF_GPU_STATE.vulkan.last_record_fail_code = i32(result)
		return false
	}
	frame.compute_completion_value = signal_value
	return true
}

vulkan_submit_graphics :: proc(frame: ^Vulkan_Frame, image_index: u32, compute_wait_value: u64 = 0) -> bool {
	if int(image_index) >= len(BF_GPU_STATE.vulkan.swapchain.render_finished) {
		log.errorf("[BF_GPU/Vulkan] submit: image index %d out of range (%d images)", image_index, len(BF_GPU_STATE.vulkan.swapchain.render_finished))
		return false
	}

	// A successful graphics submission gets a unique completion value.
	BF_GPU_STATE.vulkan.graphics_timeline_value += 1
	signal_value := BF_GPU_STATE.vulkan.graphics_timeline_value

	// The per-image WSI semaphore is only signalled when a present follows.
	signal_semaphores: [2]vk.Semaphore
	signal_values: [2]u64
	signal_count: u32
	if render_probe_no_present() {
		signal_semaphores[0] = BF_GPU_STATE.vulkan.graphics_timeline
		signal_values[0] = signal_value
		signal_count = 1
	} else {
		signal_semaphores[0] = BF_GPU_STATE.vulkan.swapchain.render_finished[image_index]
		signal_values[0] = 0
		signal_semaphores[1] = BF_GPU_STATE.vulkan.graphics_timeline
		signal_values[1] = signal_value
		signal_count = 2
	}

	// Wait list: WSI acquire, transfer timeline (asset uploads), compute timeline.
	// Arrays are sized to 5 so dedicated paths can populate higher indices.
	wait_semaphores: [5]vk.Semaphore
	wait_stages: [5]vk.PipelineStageFlags2
	wait_values: [5]u64
	wait_count: u32 = 0
	if !render_probe_no_acquire_wait() {
		wait_semaphores[wait_count] = frame.image_available
		wait_stages[wait_count] = {.COLOR_ATTACHMENT_OUTPUT}
		wait_values[wait_count] = 0
		wait_count += 1
	}
	if BF_GPU_STATE.vulkan.dedicated_transfer_queue_available &&
	   BF_GPU_STATE.vulkan.transfer_timeline != cast(vk.Semaphore)0 &&
	   !render_probe_no_transfer_wait() {
		wait_semaphores[wait_count] = BF_GPU_STATE.vulkan.transfer_timeline
		wait_stages[wait_count] = {.VERTEX_SHADER, .COMPUTE_SHADER, .FRAGMENT_SHADER}
		if BF_GPU_STATE.vulkan.ray_tracing_available {
			wait_stages[wait_count] += {.ACCELERATION_STRUCTURE_BUILD_KHR}
		}
		wait_values[wait_count] = BF_GPU_STATE.vulkan.transfer_timeline_value
		wait_count += 1
	}
	if compute_wait_value > 0 && BF_GPU_STATE.vulkan.compute_timeline != cast(vk.Semaphore)0 {
		wait_semaphores[wait_count] = BF_GPU_STATE.vulkan.compute_timeline
		// The compute segment ends with the compaction transport clear + host copy;
		// include TRANSFER so the graphics-queue compaction is ordered after them.
		wait_stages[wait_count] = {.DRAW_INDIRECT, .VERTEX_SHADER, .FRAGMENT_SHADER, .COMPUTE_SHADER, .TRANSFER}
		if BF_GPU_STATE.vulkan.ray_tracing_available {
			wait_stages[wait_count] += {.ACCELERATION_STRUCTURE_BUILD_KHR}
		}
		wait_values[wait_count] = compute_wait_value
		wait_count += 1
	} else {
		// No compute submission carried the upload pass, so this graphics submit
		// records the streamed page copies and must wait on the sparse bind.
		bind_sem, bind_value := vulkan_vt_bind_wait()
		if bind_value > 0 && bind_sem != {} {
			wait_semaphores[wait_count] = bind_sem
			wait_stages[wait_count] = {.TRANSFER, .VERTEX_SHADER, .FRAGMENT_SHADER, .COMPUTE_SHADER}
			if BF_GPU_STATE.vulkan.ray_tracing_available {
				wait_stages[wait_count] += {.ACCELERATION_STRUCTURE_BUILD_KHR}
			}
			wait_values[wait_count] = bind_value
			wait_count += 1
		}
	}
	// Without a dedicated compute queue the state pass records on graphics and
	// updates the persistent state buffer in place; order it behind the previous frame.
	if VULKAN_ANIM_SM_PENDING && compute_wait_value == 0 && signal_value > 1 &&
	   BF_GPU_STATE.vulkan.graphics_timeline != cast(vk.Semaphore)0 {
		wait_semaphores[wait_count] = BF_GPU_STATE.vulkan.graphics_timeline
		wait_stages[wait_count] = {.TRANSFER, .COMPUTE_SHADER}
		wait_values[wait_count] = signal_value - 1
		wait_count += 1
	}

	wait_infos: [5]vk.SemaphoreSubmitInfo
	for i in 0 ..< wait_count {
		wait_infos[i] = vk.SemaphoreSubmitInfo {
			sType     = .SEMAPHORE_SUBMIT_INFO,
			semaphore = wait_semaphores[i],
			value     = wait_values[i],
			stageMask = wait_stages[i],
		}
	}
	signal_infos: [2]vk.SemaphoreSubmitInfo
	for i in 0 ..< signal_count {
		signal_infos[i] = vk.SemaphoreSubmitInfo {
			sType     = .SEMAPHORE_SUBMIT_INFO,
			semaphore = signal_semaphores[i],
			value     = signal_values[i],
			stageMask = {.ALL_COMMANDS},
		}
	}
	cmd_info := [1]vk.CommandBufferSubmitInfo {
		{
			sType         = .COMMAND_BUFFER_SUBMIT_INFO,
			commandBuffer = frame.command_buffer,
		},
	}
	submit_info := vk.SubmitInfo2 {
		sType                    = .SUBMIT_INFO_2,
		waitSemaphoreInfoCount   = wait_count,
		pWaitSemaphoreInfos      = &wait_infos[0] if wait_count > 0 else nil,
		commandBufferInfoCount   = 1,
		pCommandBufferInfos      = &cmd_info[0],
		signalSemaphoreInfoCount = signal_count,
		pSignalSemaphoreInfos    = &signal_infos[0],
	}
	result := vk.QueueSubmit2(BF_GPU_STATE.vulkan.graphics_queue, 1, &submit_info, {})
	if result != .SUCCESS {
		vulkan_note_device_lost(result)
		log.errorf("[BF_GPU/Vulkan] vkQueueSubmit2 failed: %v", result)
		// Do not leave the counter in an inconsistent state
		BF_GPU_STATE.vulkan.graphics_timeline_value -= 1
		BF_GPU_STATE.vulkan.last_record_fail_code = i32(result)
		return false
	}
	frame.completion_value = signal_value
	// A fresh submission has not been observed by the poll; clear the per-slot
	// dedup flag so it signals once the GPU reaches signal_value.
	frame.completion_signaled = false
	return true
}

// Submits a one-shot command buffer on the graphics queue, signals the graphics
// timeline, and waits for that value (avoids vkQueueWaitIdle).
@(private)
vulkan_submit_graphics_and_wait :: proc(cmd: vk.CommandBuffer) -> bool {
	if BF_GPU_STATE.vulkan.device == nil || BF_GPU_STATE.vulkan.graphics_queue == {} do return false
	if BF_GPU_STATE.vulkan.graphics_timeline == cast(vk.Semaphore)0 do return false

	value := BF_GPU_STATE.vulkan.graphics_timeline_value + 1

	wait_semaphores: [2]vk.Semaphore
	wait_values: [2]u64
	wait_stages: [2]vk.PipelineStageFlags2
	wait_count: u32
	if BF_GPU_STATE.vulkan.dedicated_transfer_queue_available &&
	   BF_GPU_STATE.vulkan.transfer_timeline != cast(vk.Semaphore)0 {
		wait_semaphores[wait_count] = BF_GPU_STATE.vulkan.transfer_timeline
		wait_values[wait_count] = BF_GPU_STATE.vulkan.transfer_timeline_value
		wait_stages[wait_count] = {.ALL_COMMANDS}
		wait_count += 1
	}
	// One-shot work must not overtake an in-flight compute submission that
	// reads / writes the same arenas (buffer resizes run on this path).
	if BF_GPU_STATE.vulkan.compute_timeline != cast(vk.Semaphore)0 &&
	   BF_GPU_STATE.vulkan.compute_timeline_value > 0 {
		wait_semaphores[wait_count] = BF_GPU_STATE.vulkan.compute_timeline
		wait_values[wait_count] = BF_GPU_STATE.vulkan.compute_timeline_value
		wait_stages[wait_count] = {.ALL_COMMANDS}
		wait_count += 1
	}

	wait_infos: [2]vk.SemaphoreSubmitInfo
	for i in 0 ..< wait_count {
		wait_infos[i] = vk.SemaphoreSubmitInfo {
			sType     = .SEMAPHORE_SUBMIT_INFO,
			semaphore = wait_semaphores[i],
			value     = wait_values[i],
			stageMask = wait_stages[i],
		}
	}
	signal_info := [1]vk.SemaphoreSubmitInfo {
		{
			sType     = .SEMAPHORE_SUBMIT_INFO,
			semaphore = BF_GPU_STATE.vulkan.graphics_timeline,
			value     = value,
			stageMask = {.ALL_COMMANDS},
		},
	}
	cmd_info := [1]vk.CommandBufferSubmitInfo {
		{
			sType         = .COMMAND_BUFFER_SUBMIT_INFO,
			commandBuffer = cmd,
		},
	}
	submit_info := vk.SubmitInfo2 {
		sType                    = .SUBMIT_INFO_2,
		waitSemaphoreInfoCount   = wait_count,
		pWaitSemaphoreInfos      = &wait_infos[0] if wait_count > 0 else nil,
		commandBufferInfoCount   = 1,
		pCommandBufferInfos      = &cmd_info[0],
		signalSemaphoreInfoCount = 1,
		pSignalSemaphoreInfos    = &signal_info[0],
	}
	if vk.QueueSubmit2(BF_GPU_STATE.vulkan.graphics_queue, 1, &submit_info, {}) != .SUCCESS {
		return false
	}
	BF_GPU_STATE.vulkan.graphics_timeline_value = value
	return vulkan_wait_graphics_timeline(value)
}

// Submits a command buffer on the dedicated transfer queue and signals
// transfer_timeline. No-op when no dedicated transfer family exists.
// Recording `transfer_cmd` is the caller's responsibility.
vulkan_submit_transfer :: proc(transfer_cmd: vk.CommandBuffer) -> bool {
	if !BF_GPU_STATE.vulkan.dedicated_transfer_queue_available do return true
	if BF_GPU_STATE.vulkan.transfer_queue == {} do return false

	BF_GPU_STATE.vulkan.transfer_timeline_value += 1
	signal_value := BF_GPU_STATE.vulkan.transfer_timeline_value

	// Order the transfer behind the last submitted graphics frame: asset
	// destinations may still be read by the previous frame. The wait is on the
	// host-submitted value, so it never blocks the CPU.
	wait_semaphores: [2]vk.Semaphore
	wait_values: [2]u64
	wait_stages: [2]vk.PipelineStageFlags2
	wait_count: u32
	if BF_GPU_STATE.vulkan.graphics_timeline != cast(vk.Semaphore)0 {
		wait_semaphores[wait_count] = BF_GPU_STATE.vulkan.graphics_timeline
		wait_values[wait_count] = BF_GPU_STATE.vulkan.graphics_timeline_value
		wait_stages[wait_count] = {.TRANSFER}
		wait_count += 1
	}
	if BF_GPU_STATE.vulkan.compute_timeline != cast(vk.Semaphore)0 &&
	   BF_GPU_STATE.vulkan.compute_timeline_value > 0 &&
	   BF_GPU_STATE.vulkan.queues.transfer != BF_GPU_STATE.vulkan.queues.compute {
		wait_semaphores[wait_count] = BF_GPU_STATE.vulkan.compute_timeline
		wait_values[wait_count] = BF_GPU_STATE.vulkan.compute_timeline_value
		wait_stages[wait_count] = {.TRANSFER}
		wait_count += 1
	}

	wait_infos: [2]vk.SemaphoreSubmitInfo
	for i in 0 ..< wait_count {
		wait_infos[i] = vk.SemaphoreSubmitInfo {
			sType     = .SEMAPHORE_SUBMIT_INFO,
			semaphore = wait_semaphores[i],
			value     = wait_values[i],
			stageMask = wait_stages[i],
		}
	}
	signal_info := [1]vk.SemaphoreSubmitInfo {
		{
			sType     = .SEMAPHORE_SUBMIT_INFO,
			semaphore = BF_GPU_STATE.vulkan.transfer_timeline,
			value     = signal_value,
			stageMask = {.ALL_COMMANDS},
		},
	}
	cmd_info := [1]vk.CommandBufferSubmitInfo {
		{
			sType         = .COMMAND_BUFFER_SUBMIT_INFO,
			commandBuffer = transfer_cmd,
		},
	}
	submit_info := vk.SubmitInfo2 {
		sType                    = .SUBMIT_INFO_2,
		waitSemaphoreInfoCount   = wait_count,
		pWaitSemaphoreInfos      = &wait_infos[0] if wait_count > 0 else nil,
		commandBufferInfoCount   = 1,
		pCommandBufferInfos      = &cmd_info[0],
		signalSemaphoreInfoCount = 1,
		pSignalSemaphoreInfos    = &signal_info[0],
	}
	result := vk.QueueSubmit2(BF_GPU_STATE.vulkan.transfer_queue, 1, &submit_info, {})
	if result != .SUCCESS {
		log.errorf("[BF_GPU/Vulkan] transfer vkQueueSubmit2 failed: %v", result)
		BF_GPU_STATE.vulkan.transfer_timeline_value -= 1
		return false
	}
	return true
}
vulkan_present :: proc(image_index: u32) -> vk.Result {
	if int(image_index) >= len(BF_GPU_STATE.vulkan.swapchain.render_finished) {
		log.errorf("[BF_GPU/Vulkan] present: image index %d out of range", image_index)
		return .ERROR_UNKNOWN
	}
	swapchains := [1]vk.SwapchainKHR{BF_GPU_STATE.vulkan.swapchain.handle}
	image_indices := [1]u32{image_index}
	wait_semaphores := [1]vk.Semaphore{BF_GPU_STATE.vulkan.swapchain.render_finished[image_index]}

	present_info := vk.PresentInfoKHR {
		sType              = .PRESENT_INFO_KHR,
		waitSemaphoreCount = 1,
		pWaitSemaphores    = &wait_semaphores[0],
		swapchainCount     = 1,
		pSwapchains        = &swapchains[0],
		pImageIndices      = &image_indices[0],
	}

	return vk.QueuePresentKHR(BF_GPU_STATE.vulkan.present_queue, &present_info)
}
vulkan_recreate_swapchain :: proc() -> bool {
	if BF_GPU_STATE.vulkan.device == nil do return false

	// Timeline waits prove submissions finished but not that present consumed the
	// render_finished semaphores. Destroying them while a present is pending is
	// invalid and crashes some drivers (observed: igvk64 access violation), so
	// vkDeviceWaitIdle is the only mechanism here that drains the present queue.
	vk.DeviceWaitIdle(BF_GPU_STATE.vulkan.device)

	vulkan_destroy_swapchain()

	if !vulkan_create_swapchain() do return false
	if !vulkan_create_swapchain_image_views() {
		vulkan_destroy_swapchain()
		return false
	}
	// Dependent resources (HDR target, depth, HiZ, framebuffers) recreate
	// against the new swapchain extent.
	vulkan_recreate_dependent_resources()
	window_clear_resize()

	log.infof(
		"[BF_GPU/Vulkan] Swapchain recreated: %dx%d",
		BF_GPU_STATE.vulkan.swapchain.extent.width,
		BF_GPU_STATE.vulkan.swapchain.extent.height,
	)
	BF_GPU_STATE.vulkan.swapchain_recreate_count += 1
	return true
}

// Swapchain-recreation hook for targets whose lifetime tracks the swapchain
// extent. Dynamic rendering picks up the new colour/depth views at record time.
vulkan_recreate_dependent_resources :: proc() {
	vulkan_traditional_recreate_depth_attachment()
	vulkan_hiz_recreate()
}

// Rebuilds extent-bound targets when the viewport cell or render scale changed
// without a swapchain recreation. Runs at frame start before any command buffer
// records; the device wait drains other in-flight slots before their sampled
// targets are destroyed.
@(private)
vulkan_sync_extent_targets :: proc() {
	if !BF_GPU_STATE.vulkan.post_chain.initialized do return
	target := vulkan_traditional_render_extent()
	if target.width == 0 || target.height == 0 do return
	current := BF_GPU_STATE.vulkan.post_chain.render_extent
	if target.width == current.width && target.height == current.height do return
	vk.DeviceWaitIdle(BF_GPU_STATE.vulkan.device)
	vulkan_traditional_recreate_depth_attachment()
	vulkan_hiz_recreate()
}
vulkan_wait_graphics_timeline :: proc(value: u64) -> bool {
	if value == 0 do return true

	semaphores := [1]vk.Semaphore{BF_GPU_STATE.vulkan.graphics_timeline}
	values := [1]u64{value}
	wait_info := vk.SemaphoreWaitInfo {
		sType          = .SEMAPHORE_WAIT_INFO,
		semaphoreCount = 1,
		pSemaphores    = &semaphores[0],
		pValues        = &values[0],
	}

	result := vk.WaitSemaphores(BF_GPU_STATE.vulkan.device, &wait_info, 0xFFFFFFFFFFFFFFFF)
	if result != .SUCCESS {
		if !BF_GPU_STATE.vulkan.device_lost {
			counter: u64 = 0
			_ = vk.GetSemaphoreCounterValue(BF_GPU_STATE.vulkan.device, BF_GPU_STATE.vulkan.graphics_timeline, &counter)
			fmt.printfln(
				"[BF_GPU/Vulkan] vkWaitSemaphores failed: %v value=%d counter=%d submitted=%d",
				result, value, counter, BF_GPU_STATE.vulkan.graphics_timeline_value,
			)
		}
		vulkan_note_device_lost(result)
		BF_GPU_STATE.vulkan.last_record_fail_code = i32(result)
		return false
	}
	return true
}

// Blocks until the compute timeline reaches `value`. Needed before resetting
// a slot's compute command buffer: a graphics-submit failure can leave compute
// work pending that the graphics wait did not cover.
vulkan_wait_compute_timeline :: proc(value: u64) -> bool {
	if value == 0 do return true
	if BF_GPU_STATE.vulkan.compute_timeline == cast(vk.Semaphore)0 do return true

	semaphores := [1]vk.Semaphore{BF_GPU_STATE.vulkan.compute_timeline}
	values := [1]u64{value}
	wait_info := vk.SemaphoreWaitInfo {
		sType          = .SEMAPHORE_WAIT_INFO,
		semaphoreCount = 1,
		pSemaphores    = &semaphores[0],
		pValues        = &values[0],
	}
	result := vk.WaitSemaphores(BF_GPU_STATE.vulkan.device, &wait_info, 0xFFFFFFFFFFFFFFFF)
	if result != .SUCCESS {
		if !BF_GPU_STATE.vulkan.device_lost {
			log.errorf("[BF_GPU/Vulkan] compute vkWaitSemaphores failed: %v", result)
		}
		vulkan_note_device_lost(result)
		BF_GPU_STATE.vulkan.last_record_fail_code = i32(result)
		return false
	}
	return true
}
vulkan_transition_swapchain_to_color_attachment :: proc(
	command_buffer: vk.CommandBuffer,
	image_index: u32,
) {
	swapchain := &BF_GPU_STATE.vulkan.swapchain

	// The acquire semaphore wait happens at COLOR_ATTACHMENT_OUTPUT, so the layout
	// transition must create its dependency there (an empty srcStageMask was
	// unsynchronized with vkAcquireNextImageKHR).
	src_access: vk.AccessFlags2 = {}
	if swapchain.image_layouts[image_index] != .PRESENT_SRC_KHR {
		src_access = {.COLOR_ATTACHMENT_WRITE}
	}

	vulkan_image_barrier(
		command_buffer,
		swapchain.images[image_index],
		{.COLOR_ATTACHMENT_OUTPUT},
		src_access,
		{.COLOR_ATTACHMENT_OUTPUT},
		{.COLOR_ATTACHMENT_READ, .COLOR_ATTACHMENT_WRITE},
		swapchain.image_layouts[image_index],
		.COLOR_ATTACHMENT_OPTIMAL,
	)

	swapchain.image_layouts[image_index] = .COLOR_ATTACHMENT_OPTIMAL
}
vulkan_transition_swapchain_to_present :: proc(
	command_buffer: vk.CommandBuffer,
	image_index: u32,
) {
	swapchain := &BF_GPU_STATE.vulkan.swapchain

	vulkan_image_barrier(
		command_buffer,
		swapchain.images[image_index],
		{.COLOR_ATTACHMENT_OUTPUT},
		{.COLOR_ATTACHMENT_WRITE},
		{},
		{},
		.COLOR_ATTACHMENT_OPTIMAL,
		.PRESENT_SRC_KHR,
	)

	swapchain.image_layouts[image_index] = .PRESENT_SRC_KHR
}
vulkan_record_clear_pass :: proc(frame: ^Vulkan_Frame, image_index: u32) {
	swapchain := &BF_GPU_STATE.vulkan.swapchain

	vulkan_transition_swapchain_to_color_attachment(frame.command_buffer, image_index)

	// Swapchain formats are only fast-cleared for all-0 / all-1 values; a custom
	// background colour would warn (BestPractices-ClearColor).
	clear_value := vk.ClearValue {
		color = vk.ClearColorValue{float32 = [4]f32{0, 0, 0, 0}},
	}

	color_attachment := vk.RenderingAttachmentInfo {
		sType       = .RENDERING_ATTACHMENT_INFO,
		imageView   = swapchain.image_views[image_index],
		imageLayout = .COLOR_ATTACHMENT_OPTIMAL,
		loadOp      = .CLEAR,
		storeOp     = .STORE,
		clearValue  = clear_value,
	}

	rendering_info := vk.RenderingInfo {
		sType = .RENDERING_INFO,
		renderArea = vk.Rect2D{offset = vk.Offset2D{x = 0, y = 0}, extent = swapchain.extent},
		layerCount = 1,
		colorAttachmentCount = 1,
		pColorAttachments = &color_attachment,
	}

	vk.CmdBeginRendering(frame.command_buffer, &rendering_info)

	vk.CmdEndRendering(frame.command_buffer)

	vulkan_transition_swapchain_to_present(frame.command_buffer, image_index)
}
