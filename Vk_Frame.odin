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
	// (upload + culling + compaction). Zero when async compute culling is
	// off or the device has no separate compute family.
	compute_command_pool:   vk.CommandPool,
	compute_command_buffer: vk.CommandBuffer,
	// WSI acquire semaphore. The present side uses the per-swapchain-image
	// semaphores in Vulkan_Swapchain.render_finished.
	image_available: vk.Semaphore,
	// Graphics submission that last used this frame slot.
	// 0 means the slot has never been submitted.
	completion_value: u64,
	// Compute submission paired with completion_value. Graphics waits on it,
	// so the graphics value completing implies this one completed too.
	compute_completion_value: u64,
	// True once vulkan_poll_graphics_completion() has released the
	// BF_DAG GPU-completion external node for this slot's submission.
	// Prevents double-signal when polling multiple times across frames.
	completion_signaled: bool,
}

// vulkan_graphics_timeline_counter reads the graphics timeline semaphore value
// without blocking. Returns 0 when the device/timeline is unavailable, which
// callers treat as "nothing completed yet".
vulkan_graphics_timeline_counter :: proc() -> u64 {
	if !VULKAN_STATE.initialized do return 0
	if VULKAN_STATE.device == nil do return 0
	if VULKAN_STATE.graphics_timeline == cast(vk.Semaphore)0 do return 0

	counter: u64 = 0
	result := vk.GetSemaphoreCounterValue(VULKAN_STATE.device, VULKAN_STATE.graphics_timeline, &counter)
	if result != .SUCCESS {
		log.errorf("[BF_GPU/Vulkan] vkGetSemaphoreCounterValue failed: %v", result)
		return 0
	}
	return counter
}

// vulkan_async_compute_active reports whether the culling chain runs on the
// dedicated compute queue this session; anything missing falls back to the
// single-submission graphics path.
vulkan_async_compute_active :: proc() -> bool {
	if !VULKAN_STATE.async_compute_requested do return false
	if VULKAN_STATE.device == nil do return false
	if VULKAN_STATE.compute_timeline == cast(vk.Semaphore)0 do return false
	for &f in VULKAN_STATE.frames {
		if f.compute_command_buffer == {} do return false
	}
	return true
}

// vulkan_compute_timeline_counter mirrors vulkan_graphics_timeline_counter.
// Non-blocking; 0 means nothing completed / no compute path.
vulkan_compute_timeline_counter :: proc() -> u64 {
	if !VULKAN_STATE.initialized do return 0
	if VULKAN_STATE.device == nil do return 0
	if VULKAN_STATE.compute_timeline == cast(vk.Semaphore)0 do return 0

	counter: u64 = 0
	result := vk.GetSemaphoreCounterValue(VULKAN_STATE.device, VULKAN_STATE.compute_timeline, &counter)
	if result != .SUCCESS {
		log.errorf("[BF_GPU/Vulkan] compute vkGetSemaphoreCounterValue failed: %v", result)
		return 0
	}
	return counter
}

// process_completion_signals fires the BF_DAG GPU-completion node and reaps the
// per-completion garbage for every slot whose completion_value is <= the
// current counter and has not yet been signaled. Pure state-machine logic so
// tests can drive it without a device. Returns the number newly signaled.
process_completion_signals :: proc(current_counter: u64) -> int {
	signaled := 0
	for &f in VULKAN_STATE.frames {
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

// vulkan_poll_graphics_completion is the non-blocking completion point: it
// releases the BF_DAG node for every slot whose timeline value was reached.
// No-op when nothing is in flight / the device or timeline is gone.
vulkan_poll_graphics_completion :: proc() -> int {
	if !VULKAN_STATE.initialized do return 0
	counter := vulkan_graphics_timeline_counter()
	signaled := process_completion_signals(counter)

	diag_record_timeline_values(
		VULKAN_STATE.graphics_timeline_value,
		counter,
		VULKAN_STATE.transfer_timeline_value,
		vulkan_asset_transfer_counter(),
		VULKAN_STATE.compute_timeline_value,
		vulkan_compute_timeline_counter(),
		vulkan_async_compute_active(),
	)

	submitted, signaled_slots, completed_slots: u32
	oldest: u64
	for &f in VULKAN_STATE.frames {
		if f.completion_value == 0 do continue
		submitted += 1
		if f.completion_signaled do signaled_slots += 1
		if f.completion_value <= counter do completed_slots += 1
		if !f.completion_signaled && (oldest == 0 || f.completion_value < oldest) {
			oldest = f.completion_value
		}
	}
	diag_record_frames_completed(
		MODULE_STATE_VALUE.frame_ctx.frame_idx,
		submitted,
		signaled_slots,
		completed_slots,
		oldest,
	)
	return signaled
}

// vulkan_flush_pending_completion_signals is a final non-blocking sweep from
// vulkan_shutdown (after vkDeviceWaitIdle), signaling any slot still pending.
vulkan_flush_pending_completion_signals :: proc() -> int {
	if !VULKAN_STATE.initialized do return 0
	counter := vulkan_graphics_timeline_counter()
	return process_completion_signals(counter)
}

//* =========== DRAW ==================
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

// vulkan_frame_fail records the stage that aborted the current frame and
// returns false. The frame runs on a DAG worker whose context has no logger,
// so callers report this label through printfln instead.
@(private)
vulkan_frame_fail :: proc(stage: cstring) -> bool {
	VULKAN_STATE.last_record_fail = stage
	return false
}

// vulkan_frame_fail_code records a non-zero vk.Result alongside the stage, for
// failures where the driver's return code is the actionable detail.
@(private)
vulkan_frame_fail_code :: proc(stage: cstring, code: i32) -> bool {
	VULKAN_STATE.last_record_fail = stage
	VULKAN_STATE.last_record_fail_code = code
	return false
}

// vulkan_last_record_fail returns the stage recorded by the most recent failed
// record_frame, or nil when the last frame succeeded.
vulkan_last_record_fail :: proc() -> cstring {
	return VULKAN_STATE.last_record_fail
}

// vulkan_last_record_fail_code returns the vk.Result stored by the most recent
// failed record_frame (0 when the stage carries no result code).
vulkan_last_record_fail_code :: proc() -> i32 {
	return VULKAN_STATE.last_record_fail_code
}

// vulkan_acquire_skip_count / vulkan_swapchain_recreate_count expose the frame
// path's presentation-pressure counters for the diagnostics dump.
vulkan_acquire_skip_count :: proc() -> u64 {
	return VULKAN_STATE.acquire_skip_count
}
vulkan_swapchain_recreate_count :: proc() -> u64 {
	return VULKAN_STATE.swapchain_recreate_count
}

vulkan_frame :: proc(gpu: ^GPU_Scene, ctx: ^Frame_Context_State) -> bool {
	if !VULKAN_STATE.initialized do return vulkan_frame_fail("not-initialized")
	VULKAN_STATE.last_record_fail = nil
	VULKAN_STATE.last_record_fail_code = 0

	prof := vkprof_on()
	p0, p1, p2, p3, p4, p5, p6, p7, p8: time.Tick
	if prof {
		p0 = time.tick_now()
		p1 = p0; p2 = p0; p3 = p0; p4 = p0; p5 = p0; p6 = p0; p7 = p0; p8 = p0
	}
	ms :: proc(a, b: time.Tick) -> f64 {
		return f64(time.duration_nanoseconds(time.tick_diff(a, b))) / 1.0e6
	}

	// Poll every frame slot first so a slot whose GPU work finished mid-frame
	// still signals promptly. Non-blocking.
	vulkan_poll_graphics_completion()
	if prof do p1 = time.tick_now()

	// Retire torn-out panel submissions before touching the shared UI atlas /
	// backdrop; popup windows present on their own device objects.
	gpu_ui_targets_wait()

	frame := &VULKAN_STATE.frames[VULKAN_STATE.frame_index]

	// The slot's command buffer / acquire semaphore cannot be reused until its
	// previous graphics submission completed (the poll above handled the
	// signal release for this slot).
	wait_ns: u64 = 0
	if frame.completion_value > 0 {
		wait_begin := time.tick_now()
		if !vulkan_wait_graphics_timeline(frame.completion_value) do return vulkan_frame_fail("gpu-timeline-wait")
		wait_ns = u64(time.duration_nanoseconds(time.tick_since(wait_begin)))
	}
	// The graphics wait covers this slot's compute submission only when the
	// graphics submit waited on it. If a previous frame failed after
	// vulkan_submit_compute, that compute work is still pending; wait before
	// the reset below reuses the compute command buffer.
	if frame.compute_completion_value > 0 {
		if !vulkan_wait_compute_timeline(frame.compute_completion_value) do return vulkan_frame_fail("compute-timeline-wait")
	}
	if render_probe_enabled() && wait_ns > 20_000_000 {
		fmt.printfln("[PROBE]   slotwait f=%d val=%d wait=%.2fms",
			MODULE_STATE_VALUE.frame_ctx.frame_idx, frame.completion_value,
			f64(wait_ns) / 1.0e6)
	}
	diag_take_gpu_wait_ns(MODULE_STATE_VALUE.frame_ctx.frame_idx, wait_ns)
	if prof do p2 = time.tick_now()

	// The wait above proves this frame slot's previous submission completed, so
	// its query results are readable now (during recording they are reset).
	vulkan_diag_collect_timestamps(MODULE_STATE_VALUE.frame_ctx.frame_idx)

	// Feed the completed frame's culling time to the Morton auto-selector and
	// latch this frame's path before any pass reads vulkan_morton_active().
	vulkan_morton_autotune_begin_frame(MODULE_STATE_VALUE.frame_ctx.frame_idx)

	// The slot's previous submission is complete, so its host-visible culling
	// counter array holds final numbers. Sample it for the diagnostics.
	vulkan_culling_stats_sample(int(VULKAN_STATE.frame_index))
	vulkan_compact_count_sample(int(VULKAN_STATE.frame_index))

	// Virtual-texture streaming: consume the completed slot's feedback. The
	// upload pump runs after image acquire below so a skipped frame never claims
	// pages that will not be recorded.
	if vulkan_vt_stream_initialized() {
		vulkan_vt_stream_sample(int(VULKAN_STATE.frame_index))
	}

	// Reclaim staging buffers whose async transfer has completed.
	vulkan_collect_asset_staging()

	// Reset the upload ring slot; the timeline wait proved the GPU consumed it.
	vulkan_upload_ring_reset_slot(u32(VULKAN_STATE.frame_index))

	// Slow-path diagnostics: heap-budget query + VMA defrag on their
	// own periods. diag_maybe_tick is internally rate-limited.
	diag_maybe_tick(MODULE_STATE_VALUE.frame_ctx.frame_idx)
	if prof do p3 = time.tick_now()

	if window_resize_pending() {
		// A resize can fail transiently (minimised / mid-drag surface); keep
		// resize_pending set and retry next frame.
		_ = vulkan_recreate_swapchain()
		return true
	}
	image_index: u32
	acquire_result: vk.Result = .SUCCESS
	if render_probe_no_present() {
		// Explicit no-present probe: render without the WSI acquire/present
		// handshake (profiling only). Capture mode still acquires + presents.
		if VULKAN_STATE.swapchain.image_count > 0 {
			image_index = u32(VULKAN_STATE.frame_index) % VULKAN_STATE.swapchain.image_count
		}
	} else {
		image_index, acquire_result = vulkan_acquire_next_image(frame)
	}
	if acquire_result == .ERROR_OUT_OF_DATE_KHR {
		if !vulkan_recreate_swapchain() do return vulkan_frame_fail_code("acquire-out-of-date-recreate", i32(acquire_result))
		return true
	}
	if acquire_result == .TIMEOUT || acquire_result == .NOT_READY {
		// No image available yet (busy / presenting / minimised). Some drivers
		// (Intel UHD on Windows) return NOT_READY with a zero timeout instead of
		// TIMEOUT; skip the frame without failing the graph. Popup panels are
		// independent and still get their frame.
		VULKAN_STATE.acquire_skip_count += 1
		gpu_ui_present_targets()
		return true
	}

	if acquire_result != .SUCCESS && acquire_result != .SUBOPTIMAL_KHR {
		log.errorf("[BF_GPU/Vulkan] vkAcquireNextImageKHR failed: %v", acquire_result)
		return vulkan_frame_fail_code("acquire", i32(acquire_result))
	}
	if prof do p4 = time.tick_now()

	// Virtual-texture streaming: bind this frame's pages in one vkQueueBindSparse
	// and stage the tile + dirty-table copies for the upload pass. Acquire has
	// succeeded, so the copies are guaranteed to be recorded and submitted.
	if vulkan_vt_stream_initialized() {
		vulkan_vt_stream_pump()
	}

	// This slot owns its physical copy of the per-frame buffers. Swap the active
	// set in and refresh the address mirror before recording, so this frame
	// writes its own buffers instead of ones the previous frame still reads.
	if ctx != nil {
		frame_context_swap_slot_buffers(ctx)
		vulkan_upload_swap_slot_cursors()
		refresh_frame_addresses(ctx)
		// The one-shot parity readback stages its host buffer here, after the
		// slot's buffers are active and before recording starts.
		readback_prepare(gpu, ctx)
	}

	// Refresh the slot's static descriptor sets before recording starts;
	// updating a bound set during recording invalidates the command buffer.
	if vulkan_traditional_initialized() {
		vulkan_traditional_prepare_frame_sets(int(VULKAN_STATE.frame_index))
	}

	// Upload dirty UI atlas pages before recording; the upload uses its own
	// one-shot command buffer and must not run while the frame buffer records.
	vulkan_ui_prepare_frame()

	if !vulkan_begin_command_buffer(frame.command_buffer) do return vulkan_frame_fail("begin-graphics-cmd")

	// Async compute: record the leading compute segment (upload + culling +
	// compaction) into the compute buffer. Its previous submission completed
	// because the graphics submission that waited on it completed first.
	compute_cmd: vk.CommandBuffer
	if vulkan_async_compute_active() {
		if vulkan_begin_command_buffer(frame.compute_command_buffer) {
			compute_cmd = frame.compute_command_buffer
		} else {
			log.warn("[BF_GPU/Vulkan] compute command buffer begin failed; recording culling on graphics")
		}
	}

	// The recorder owns pass order, pass-level debug labels / timestamps and
	// the frame-level synchronization2 edges. The pass bodies still record
	// their own sub-pass transitions; see Frame_Recorder.odin.
	vulkan_anim_begin_frame()
	frame_recorder_begin(&FRAME_RECORDER, frame.command_buffer, frame, ctx, gpu, image_index, compute_cmd)

	// Per-frame Render_Scene -> GPU_Scene -> Vulkan buffer upload, recorded before
	// culling so its barriers serialise the GPU dispatch against host data.
	if gpu != nil && ctx != nil {
		if !frame_recorder_add_pass(&FRAME_RECORDER, render_pass_upload(ctx)) do return false
	}

	// GPU Morton clustering (optional). It only reads transforms and writes
	// the Morton buffers, so it is independent of the culling reset that
	// follows it. Gate on the static configuration, not on the current
	// transform count: the upload pass changes that count, and the build /
	// culling decision must be sampled after the upload (inside the bodies).
	if !SCENE_HIDDEN && gpu != nil && ctx != nil && !gpu.cpu_visibility &&
	   vulkan_culling_initialized() && vulkan_morton_enabled() {
		if !frame_recorder_add_pass(&FRAME_RECORDER, render_pass_morton(ctx)) do return false
	}

	// Animation / skinning / particles resolve into the leading compute segment
	// before the culling chain: the Hi-Z depth prepass samples skinned vertices,
	// so the palettes must be ready before it is recorded.
	if !SCENE_HIDDEN && gpu != nil && ctx != nil && len(gpu.skin_models) > 0 && vulkan_anim_initialized() {
		if !frame_recorder_add_pass(&FRAME_RECORDER, render_pass_anim_blend(ctx)) do return false
	}
	if !SCENE_HIDDEN && gpu != nil && ctx != nil && len(gpu.anim_graphs) > 0 && vulkan_anim_sm_initialized() {
		if !frame_recorder_add_pass(&FRAME_RECORDER, render_pass_anim_state(ctx)) do return false
	}
	if !SCENE_HIDDEN && gpu != nil && ctx != nil && len(gpu.skin_models) > 0 && vulkan_skin_initialized() {
		if !frame_recorder_add_pass(&FRAME_RECORDER, render_pass_skin(ctx)) do return false
	}
	if !SCENE_HIDDEN && gpu != nil && ctx != nil && len(gpu.particle_emitters) > 0 && vulkan_particles_initialized() {
		if !frame_recorder_add_pass(&FRAME_RECORDER, render_pass_particles(ctx)) do return false
	}

	// CullingBounds freeze: freeze the culling camera so the culled set stays put
	// while the view camera flies around it. The first frozen frame still runs the
	// depth prepass because the active camera is the frozen cull camera then; that
	// pyramid is copied into every frame slot and kept untouched while frozen, so
	// later frozen frames cull with occlusion against the pinned pyramid.
	frozen_cull := !SCENE_HIDDEN && gpu != nil && ctx != nil && renderer_get_culling_debug_frozen()
	frozen_build := frozen_cull && vulkan_hiz_frozen_build_pending()

	// Hi-Z depth prepass (roadmap #1): render opaque depth with occlusion off,
	// rebuild the pyramid from that current-frame depth, then cull again with
	// occlusion on. Every occlusion decision then uses this frame's geometry
	// instead of a MAX_FRAMES_IN_FLIGHT-old pyramid.
	hzb_prepass := (!frozen_cull || frozen_build) && !SCENE_HIDDEN && gpu != nil && ctx != nil &&
		vulkan_traditional_hzb_prepass_available()

	// First culling pass: with the prepass it disables occlusion to produce the
	// full frustum-visible list the prepass renders; otherwise it is the final
	// cull. Frozen frames after the transition cull against the pinned pyramid.
	if !SCENE_HIDDEN && gpu != nil && ctx != nil && vulkan_culling_initialized() {
		if !frame_recorder_add_pass(&FRAME_RECORDER, render_pass_culling(ctx, hzb_prepass)) do return false
	}

	// Draw compaction: turn the sparse candidate commands into the dense list the
	// indirect-count draws consume. Skipped on the CPU visibility path.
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

	// Directional shadow map. Rendered before the shading pass that samples
	// it. Skipped while the traditional geometry target is not ready.
	if vulkan_traditional_geometry_ready() && !render_probe_skip_shadow() {
		if !frame_recorder_add_pass(&FRAME_RECORDER, render_pass_shadow(ctx)) do return false
	}

	// Forward+ light culling: one workgroup per 16x16 screen tile. Publishes
	// the per-tile point / spot index lists the traditional fragment shader
	// reads, so it must run before the shading pass. BF_GPU_LIGHT_TILES=0 skips
	// the dispatch for A/B testing (the shading pass then disables the loops).
	if !SCENE_HIDDEN && gpu != nil && ctx != nil && MODULE_STATE_VALUE.light_tiles && vulkan_light_culling_initialized() {
		if !frame_recorder_add_pass(&FRAME_RECORDER, render_pass_light_culling(ctx)) do return false
	}

	// Traditional indirect rendering + the sky / bloom / composite chain.
	// Falls back to a clear-only pass when the traditional pipeline is not
	// yet initialised (a transient state during shutdown or after a
	// pipeline-build failure).
	if vulkan_traditional_initialized() {
		if !frame_recorder_add_pass(&FRAME_RECORDER, render_pass_traditional(ctx, image_index)) do return false
	}

	// Post chain: exposure / AO / bloom / composite / FXAA. Runs after the
	// geometry pass and before Hi-Z, which rebuilds the depth pyramid the next
	// frame culls against.
	if !SCENE_HIDDEN && gpu != nil && ctx != nil && vulkan_post_chain_initialized() {
		if !frame_recorder_add_pass(&FRAME_RECORDER, post_chain_pass_decl(ctx, image_index)) do return false
	}

	// Hi-Z end-of-frame rebuild: only the fallback path (MSAA / mesh shaders /
	// prepass disabled) still builds next frame's pyramid here. The prepass path
	// built this frame's pyramid above, and frozen frames keep the pinned copy.
	if !hzb_prepass && !frozen_cull && !SCENE_HIDDEN && gpu != nil && !gpu.cpu_visibility && vulkan_hiz_initialized() {
		if !frame_recorder_add_pass(&FRAME_RECORDER, render_pass_hiz(ctx)) do return false
	}

	// Meshlet (task + mesh shader) pass. Runs after the traditional pass when
	// BF_GPU_Mesh is attached AND VK_EXT_mesh_shader is supported; otherwise
	// it is permanently a no-op.
	if !SCENE_HIDDEN && vulkan_meshlet_initialized() {
		if !frame_recorder_add_pass(&FRAME_RECORDER, render_pass_meshlet(ctx, image_index)) do return false
	}

	// Retained UI overlay. Last frame pass: the swapchain already holds the
	// composited scene, and the UI blends on top before present. The post chain
	// folds the overlay into the composite when it writes the swapchain
	// directly; this pass then records nothing (see vulkan_ui_record) and only
	// does real work on the LDR / FXAA path and when meshlets write after the
	// composite.
	if gpu_ui_frame_drawable() {
		if !frame_recorder_add_pass(&FRAME_RECORDER, render_pass_ui(ctx, image_index)) do return false
	}

	if !frame_recorder_execute(&FRAME_RECORDER) {
		stage: cstring = "execute-pass"
		if FRAME_RECORDER.failed != nil do stage = FRAME_RECORDER.failed
		return vulkan_frame_fail(stage)
	}

	// Close the compute command buffer and hand it to the compute queue before
	// the graphics submission. Graphics then waits on compute_timeline, which
	// orders the culled indirect commands and uploaded buffers before the
	// shadow / shading passes. Without a dedicated compute queue the leading
	// passes recorded into the graphics buffer and compute_wait stays 0.
	compute_wait: u64 = 0
	if compute_cmd != {} {
		compute_used := frame_recorder_compute_used(&FRAME_RECORDER)
		if !vulkan_end_command_buffer(compute_cmd) do return vulkan_frame_fail("end-compute-cmd")
		if compute_used {
			if !vulkan_submit_compute(frame) do return vulkan_frame_fail("submit-compute")
			compute_wait = frame.compute_completion_value
		}
	}

	// One-shot capture readback. The settle condition is sampled after the
	// in-frame passes (the upload pass drains pending asset uploads), so the
	// decision matches the historical post-recording sample. The descriptor
	// is a post-phase pass: frame_recorder_end records it after Submit_End.
	capture_fire := false
	if capture_enabled() {
		capture_fire = capture_should_fire()
		if capture_fire {
			if !frame_recorder_add_pass(&FRAME_RECORDER, render_pass_capture(image_index)) do return false
		}
	}

	// Parity readback: a post pass so the copies do not affect the frame's
	// measured work. BF_GPU_READBACK gates the whole path.
	if readback_armed() {
		if !frame_recorder_add_pass(&FRAME_RECORDER, render_pass_readback()) do return false
	}

	if !frame_recorder_end(&FRAME_RECORDER) {
		stage: cstring = "recorder-end"
		if FRAME_RECORDER.failed != nil do stage = FRAME_RECORDER.failed
		return vulkan_frame_fail(stage)
	}
	if prof do p5 = time.tick_now()

	if !vulkan_end_command_buffer(frame.command_buffer) do return vulkan_frame_fail("end-graphics-cmd")
	if prof do p6 = time.tick_now()
		if !vulkan_submit_graphics(frame, image_index, compute_wait) do return vulkan_frame_fail("submit-graphics")
	if prof do p7 = time.tick_now()

	// Write the parity readback before the capture path can exit the process.
	// The debug path waits for this submission; it is one-shot and gated by
	// BF_GPU_READBACK, so it never runs in a normal frame.
	if readback_armed() {
		readback_finish(frame.completion_value)
	}

	if capture_enabled() {
		// Second sample keeps the historical settle-counter cadence. The
		// readback itself is gated on the recording sample so the two can
		// never disagree.
		_ = capture_should_fire()
		if capture_fire {
			// capture_finish writes the PNG and exits the process; the acquired
			// swapchain image is not presented on this final frame.
			capture_finish(frame.completion_value)
		}

		// Present the diagnostic frames so the acquired image is released back
		// to the swapchain. Skipping this made the next vkAcquireNextImageKHR
		// reuse an image that had never been presented (and tripped the
		// non-acquired-swapchain-image validation).
		if !render_probe_no_present() {
			present_result := vulkan_present(image_index)
			if present_result == .ERROR_OUT_OF_DATE_KHR || present_result == .SUBOPTIMAL_KHR {
				if !vulkan_recreate_swapchain() do return vulkan_frame_fail("capture-recreate")
			} else if present_result != .SUCCESS {
				log.errorf("[BF_GPU/Vulkan] capture present failed: %v", present_result)
				return vulkan_frame_fail("capture-present")
			}
		}

		// Advance the frame slot in capture mode too. Without this the
		// timestamp query pool (indexed by frame slot) is written to the
		// same slot every frame and never read back, so GPU per-pass
		// timings read zero in capture.
		VULKAN_STATE.frame_index = (VULKAN_STATE.frame_index + 1) % MAX_FRAMES_IN_FLIGHT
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
			MODULE_STATE_VALUE.frame_ctx.frame_idx, present_ms)
	}
	if present_ms > 100 {
		log.warnf("[BF_GPU/Vulkan] present blocked for %.1f ms", present_ms)
	}
	if present_result == .ERROR_OUT_OF_DATE_KHR || present_result == .SUBOPTIMAL_KHR {
		if !vulkan_recreate_swapchain() do return vulkan_frame_fail("present-recreate")
	} else if present_result != .SUCCESS {
		log.errorf("[BF_GPU/Vulkan] vQueuePresentKHR failed: %v", present_result)
		return vulkan_frame_fail("present")
	}

	// Torn-out panel windows are separate swapchains; draw and present them
	// after the main frame has been submitted.
	gpu_ui_present_targets()

	VULKAN_STATE.frame_index = (VULKAN_STATE.frame_index + 1) % MAX_FRAMES_IN_FLIGHT
	if prof {
		p8 = time.tick_now()
		fmt.eprintfln("[VKPROF] f=%d poll=%.2f slotwait=%.2f diag=%.2f pre=%.2f acquire=%.2f record=%.2f end=%.2f submit=%.2f present=%.2f total=%.2f",
			MODULE_STATE_VALUE.frame_ctx.frame_idx,
			ms(p0, p1), ms(p1, p2), ms(p2, p3), ms(p3, p4), ms(p4, p5), ms(p5, p6), ms(p6, p7), ms(p7, p8), ms(p7, p8), ms(p0, p8))
	}

	return true
}
//* ///////////////////////////////////
// vulkan_submit_compute submits the frame's leading compute segment (upload +
// culling + Morton + compaction) on the dedicated compute queue.
//
// The only semaphore wait is the transfer timeline: asset streaming copies the
// chain may read. There is deliberately no wait on the previous graphics
// submission. Every resource this submission touches belongs to the frame
// slot: the per-frame buffer sets are duplicated per slot
// (Frame_Context_State.buffers / buffers_other) and the Hi-Z pyramid is
// duplicated per slot too, so the pyramid it samples was written by the same
// slot two frames ago - which the slot-completion wait at the top of
// vulkan_frame already proved complete. That is what lets the culling of frame
// N run concurrently with the graphics submission of frame N-1.
//
// Signals compute_timeline so the graphics submission that follows orders
// itself behind it. Successive compute submissions are implicitly ordered on
// their queue. No host wait is introduced.
vulkan_submit_compute :: proc(frame: ^Vulkan_Frame) -> bool {
	if frame == nil || frame.compute_command_buffer == {} do return false
	if VULKAN_STATE.device == nil || VULKAN_STATE.compute_queue == {} do return false
	if VULKAN_STATE.compute_timeline == cast(vk.Semaphore)0 do return false

	VULKAN_STATE.compute_timeline_value += 1
	signal_value := VULKAN_STATE.compute_timeline_value

	wait_semaphores: [4]vk.Semaphore
	wait_stages: [4]vk.PipelineStageFlags
	wait_values: [4]u64
	wait_count: u32 = 0
	// Serialise this compute submission behind the previous graphics submission.
	// Per-slot buffers are single-buffered (the double-buffer swap path is
	// disabled: it corrupts streamed per-slot data and device-loses), so the
	// compute upload/culling of frame N must not overwrite buffers the graphics
	// submission of frame N-1 is still reading. Graphics N waits compute N, so
	// this makes the two queues strictly ordered without a host stall.
	if VULKAN_STATE.graphics_timeline != cast(vk.Semaphore)0 && VULKAN_STATE.graphics_timeline_value > 0 {
		wait_semaphores[wait_count] = VULKAN_STATE.graphics_timeline
		wait_stages[wait_count] = {.COMPUTE_SHADER, .TRANSFER}
		wait_values[wait_count] = VULKAN_STATE.graphics_timeline_value
		wait_count += 1
	}
	if VULKAN_STATE.dedicated_transfer_queue_available &&
	   VULKAN_STATE.transfer_timeline != cast(vk.Semaphore)0 &&
	   !render_probe_no_transfer_wait() {
		wait_semaphores[wait_count] = VULKAN_STATE.transfer_timeline
		wait_stages[wait_count] = {.COMPUTE_SHADER}
		wait_values[wait_count] = VULKAN_STATE.transfer_timeline_value
		wait_count += 1
	}
	// The state pass reads and writes the carried runtime-state buffer. Order
	// this submission behind the previous compute submission so its writes are
	// visible to the carry-forward copy and the in-place update.
	if VULKAN_ANIM_SM_PENDING && VULKAN_STATE.compute_timeline_value > 1 {
		wait_semaphores[wait_count] = VULKAN_STATE.compute_timeline
		wait_stages[wait_count] = {.TRANSFER, .COMPUTE_SHADER}
		wait_values[wait_count] = VULKAN_STATE.compute_timeline_value - 1
		wait_count += 1
	}
	// The upload pass records the streamed page copies, which target pages the
	// batched vkQueueBindSparse just bound. Wait on its timeline instead of
	// stalling the host on a fence.
	bind_sem, bind_value := vulkan_vt_bind_wait()
	if bind_value > 0 && bind_sem != {} {
		wait_semaphores[wait_count] = bind_sem
		wait_stages[wait_count] = {.TRANSFER, .COMPUTE_SHADER}
		wait_values[wait_count] = bind_value
		wait_count += 1
	}

	signal_semaphores: [1]vk.Semaphore
	signal_semaphores[0] = VULKAN_STATE.compute_timeline
	signal_values := [1]u64{signal_value}
	command_buffers := [1]vk.CommandBuffer{frame.compute_command_buffer}

	timeline_info := vk.TimelineSemaphoreSubmitInfo {
		sType                     = .TIMELINE_SEMAPHORE_SUBMIT_INFO,
		waitSemaphoreValueCount   = wait_count,
		pWaitSemaphoreValues      = &wait_values[0] if wait_count > 0 else nil,
		signalSemaphoreValueCount = 1,
		pSignalSemaphoreValues    = &signal_values[0],
	}
	submit_info := vk.SubmitInfo {
		sType                = .SUBMIT_INFO,
		pNext                = &timeline_info,
		waitSemaphoreCount   = wait_count,
		pWaitSemaphores      = &wait_semaphores[0] if wait_count > 0 else nil,
		pWaitDstStageMask    = &wait_stages[0] if wait_count > 0 else nil,
		commandBufferCount   = 1,
		pCommandBuffers      = &command_buffers[0],
		signalSemaphoreCount = 1,
		pSignalSemaphores    = &signal_semaphores[0],
	}
	result := vk.QueueSubmit(VULKAN_STATE.compute_queue, 1, &submit_info, {})
	if result != .SUCCESS {
		log.errorf("[BF_GPU/Vulkan] compute vkQueueSubmit failed: %v", result)
		VULKAN_STATE.compute_timeline_value -= 1
		VULKAN_STATE.last_record_fail_code = i32(result)
		return false
	}
	frame.compute_completion_value = signal_value
	return true
}

vulkan_submit_graphics :: proc(frame: ^Vulkan_Frame, image_index: u32, compute_wait_value: u64 = 0) -> bool {
	if int(image_index) >= len(VULKAN_STATE.swapchain.render_finished) {
		log.errorf("[BF_GPU/Vulkan] submit: image index %d out of range (%d images)", image_index, len(VULKAN_STATE.swapchain.render_finished))
		return false
	}

	// A successful graphics submission gets a unique completion value.
	VULKAN_STATE.graphics_timeline_value += 1
	signal_value := VULKAN_STATE.graphics_timeline_value

	// The per-image WSI semaphore is only signalled when a present follows the
	// submit. Capture mode now presents before advancing (so the acquired image
	// is released), and only the explicit no-present probe skips it.
	signal_semaphores: [2]vk.Semaphore
	signal_values: [2]u64
	signal_count: u32
	if render_probe_no_present() {
		signal_semaphores[0] = VULKAN_STATE.graphics_timeline
		signal_values[0] = signal_value
		signal_count = 1
	} else {
		signal_semaphores[0] = VULKAN_STATE.swapchain.render_finished[image_index]
		signal_semaphores[1] = VULKAN_STATE.graphics_timeline
		signal_values[1] = signal_value
		signal_count = 2
	}
	command_buffers := [1]vk.CommandBuffer{frame.command_buffer}

	// Wait list (max 3 entries): WSI acquire, transfer timeline (asset
	// uploads), compute timeline (this frame's culling submission). The compute
	// entry is what publishes the culling chain's indirect commands and the
	// upload pass's buffer writes to the vertex / fragment / indirect stages.
	// The compute submission itself waits on the previous graphics value.
	//
	// Arrays are sized to 3 unconditionally so the dedicated paths can
	// populate higher indices; shorter lists are reported through the counts.
	wait_semaphores: [5]vk.Semaphore
	wait_stages: [5]vk.PipelineStageFlags
	wait_values: [5]u64
	wait_count: u32 = 0
	if !render_probe_no_acquire_wait() {
		wait_semaphores[wait_count] = frame.image_available
		wait_stages[wait_count] = {.COLOR_ATTACHMENT_OUTPUT}
		wait_values[wait_count] = 0
		wait_count += 1
	}
	if VULKAN_STATE.dedicated_transfer_queue_available &&
	   VULKAN_STATE.transfer_timeline != cast(vk.Semaphore)0 &&
	   !render_probe_no_transfer_wait() {
		wait_semaphores[wait_count] = VULKAN_STATE.transfer_timeline
		wait_stages[wait_count] = {.VERTEX_SHADER, .COMPUTE_SHADER, .FRAGMENT_SHADER}
		wait_values[wait_count] = VULKAN_STATE.transfer_timeline_value
		wait_count += 1
	}
	if compute_wait_value > 0 && VULKAN_STATE.compute_timeline != cast(vk.Semaphore)0 {
		wait_semaphores[wait_count] = VULKAN_STATE.compute_timeline
		// The compute segment ends with the compaction transport clear + host copy;
		// include TRANSFER (which spans the copy / clear stages) so this frame's
		// second compaction, recorded on the graphics queue, is ordered after them.
		wait_stages[wait_count] = {.DRAW_INDIRECT, .VERTEX_SHADER, .FRAGMENT_SHADER, .COMPUTE_SHADER, .TRANSFER}
		wait_values[wait_count] = compute_wait_value
		wait_count += 1
	} else {
		// No compute submission carried the upload pass, so this graphics
		// submission records the streamed page copies directly and must wait on
		// the batched sparse bind.
		bind_sem, bind_value := vulkan_vt_bind_wait()
		if bind_value > 0 && bind_sem != {} {
			wait_semaphores[wait_count] = bind_sem
			wait_stages[wait_count] = {.TRANSFER, .VERTEX_SHADER, .FRAGMENT_SHADER, .COMPUTE_SHADER}
			wait_values[wait_count] = bind_value
			wait_count += 1
		}
	}
	// Without a dedicated compute queue the state pass records on graphics and
	// updates the single persistent state buffer in place; order it behind the
	// previous graphics submission so that update is visible.
	if VULKAN_ANIM_SM_PENDING && compute_wait_value == 0 && signal_value > 1 &&
	   VULKAN_STATE.graphics_timeline != cast(vk.Semaphore)0 {
		wait_semaphores[wait_count] = VULKAN_STATE.graphics_timeline
		wait_stages[wait_count] = {.TRANSFER, .COMPUTE_SHADER}
		wait_values[wait_count] = signal_value - 1
		wait_count += 1
	}

	timeline_info := vk.TimelineSemaphoreSubmitInfo {
		sType                     = .TIMELINE_SEMAPHORE_SUBMIT_INFO,
		waitSemaphoreValueCount   = wait_count,
		pWaitSemaphoreValues      = &wait_values[0],
		signalSemaphoreValueCount = signal_count,
		pSignalSemaphoreValues    = &signal_values[0],
	}

	submit_info := vk.SubmitInfo {
		sType                = .SUBMIT_INFO,
		pNext                = &timeline_info,
		waitSemaphoreCount   = wait_count,
		pWaitSemaphores      = &wait_semaphores[0],
		pWaitDstStageMask    = &wait_stages[0],
		commandBufferCount   = 1,
		pCommandBuffers      = &command_buffers[0],
		signalSemaphoreCount = signal_count,
		pSignalSemaphores    = &signal_semaphores[0],
	}
	result := vk.QueueSubmit(VULKAN_STATE.graphics_queue, 1, &submit_info, {})
	if result != .SUCCESS {
		log.errorf("[BF_GPU/Vulkan] vkQueueSubmit failed: %v", result)
		// Do not leave the counter in an inconsistent state
		VULKAN_STATE.graphics_timeline_value -= 1
		VULKAN_STATE.last_record_fail_code = i32(result)
		return false
	}
	frame.completion_value = signal_value
	// A fresh submission has not yet been observed by the poll; clear
	// the per-slot dedup flag so vulkan_poll_graphics_completion
	// signals it once the GPU reaches signal_value. Clearing here also
	// makes the per-slot state well-defined if the slot is being
	// reused after a previous frame's poll already signalled it.
	frame.completion_signaled = false
	return true
}

// vulkan_submit_graphics_and_wait submits a one-shot command buffer on the
// graphics queue, signals the graphics timeline, and waits for that value.
// Used by blocking uploads and one-off init work so they never need
// vkQueueWaitIdle.
@(private)
vulkan_submit_graphics_and_wait :: proc(cmd: vk.CommandBuffer) -> bool {
	if VULKAN_STATE.device == nil || VULKAN_STATE.graphics_queue == {} do return false
	if VULKAN_STATE.graphics_timeline == cast(vk.Semaphore)0 do return false

	value := VULKAN_STATE.graphics_timeline_value + 1
	signal_semaphores := [1]vk.Semaphore{VULKAN_STATE.graphics_timeline}
	signal_values := [1]u64{value}
	command_buffers := [1]vk.CommandBuffer{cmd}

	wait_semaphores: [2]vk.Semaphore
	wait_values: [2]u64
	wait_stages: [2]vk.PipelineStageFlags
	wait_count: u32
	if VULKAN_STATE.dedicated_transfer_queue_available &&
	   VULKAN_STATE.transfer_timeline != cast(vk.Semaphore)0 {
		wait_semaphores[wait_count] = VULKAN_STATE.transfer_timeline
		wait_values[wait_count] = VULKAN_STATE.transfer_timeline_value
		wait_stages[wait_count] = {.ALL_COMMANDS}
		wait_count += 1
	}
	// One-shot work must not overtake an in-flight compute submission that
	// reads / writes the same arenas (buffer resizes run on this path).
	if VULKAN_STATE.compute_timeline != cast(vk.Semaphore)0 &&
	   VULKAN_STATE.compute_timeline_value > 0 {
		wait_semaphores[wait_count] = VULKAN_STATE.compute_timeline
		wait_values[wait_count] = VULKAN_STATE.compute_timeline_value
		wait_stages[wait_count] = {.ALL_COMMANDS}
		wait_count += 1
	}

	timeline_info := vk.TimelineSemaphoreSubmitInfo {
		sType                     = .TIMELINE_SEMAPHORE_SUBMIT_INFO,
		waitSemaphoreValueCount   = wait_count,
		pWaitSemaphoreValues      = &wait_values[0] if wait_count > 0 else nil,
		signalSemaphoreValueCount = 1,
		pSignalSemaphoreValues    = &signal_values[0],
	}
	submit_info := vk.SubmitInfo {
		sType                = .SUBMIT_INFO,
		pNext                = &timeline_info,
		waitSemaphoreCount   = wait_count,
		pWaitSemaphores      = &wait_semaphores[0] if wait_count > 0 else nil,
		pWaitDstStageMask    = &wait_stages[0] if wait_count > 0 else nil,
		commandBufferCount   = 1,
		pCommandBuffers      = &command_buffers[0],
		signalSemaphoreCount = 1,
		pSignalSemaphores    = &signal_semaphores[0],
	}
	if vk.QueueSubmit(VULKAN_STATE.graphics_queue, 1, &submit_info, {}) != .SUCCESS {
		return false
	}
	VULKAN_STATE.graphics_timeline_value = value
	return vulkan_wait_graphics_timeline(value)
}

// vulkan_submit_transfer submits a single command buffer on the
// dedicated transfer queue (when available) and signals
// transfer_timeline at the new value so the graphics queue (which
// waits on transfer_timeline at the start of its submit) sees the
// uploaded data. No-op when the device has no dedicated transfer
// family — in that case transfers happen on the graphics queue.
//
// The asset pipeline (Asset_Sync.odin) calls this once per frame
// after the streaming copies for that frame have been recorded into
// `transfer_cmd`. Recording is the caller's responsibility; this
// proc only handles the submit + timeline signal.
vulkan_submit_transfer :: proc(transfer_cmd: vk.CommandBuffer) -> bool {
	if !VULKAN_STATE.dedicated_transfer_queue_available do return true
	if VULKAN_STATE.transfer_queue == {} do return false

	VULKAN_STATE.transfer_timeline_value += 1
	signal_value := VULKAN_STATE.transfer_timeline_value
	signal_semaphores := [1]vk.Semaphore{VULKAN_STATE.transfer_timeline}
	signal_values := [1]u64{signal_value}

	// Order the transfer behind the last submitted graphics frame. Asset
	// destinations (arenas) may still be read by the previous frame, and the
	// graphics queue only waits on transfers for frames submitted *after* this
	// one, so the transfer itself must not overtake earlier graphics work. The
	// wait is on the host-submitted value, so it never blocks the CPU. The
	// compute timeline joins the wait when async compute owns the upload pass:
	// compute may still be reading the same arenas.
	wait_semaphores: [2]vk.Semaphore
	wait_values: [2]u64
	wait_stages: [2]vk.PipelineStageFlags
	wait_count: u32
	if VULKAN_STATE.graphics_timeline != cast(vk.Semaphore)0 {
		wait_semaphores[wait_count] = VULKAN_STATE.graphics_timeline
		wait_values[wait_count] = VULKAN_STATE.graphics_timeline_value
		wait_stages[wait_count] = {.TRANSFER}
		wait_count += 1
	}
	if VULKAN_STATE.compute_timeline != cast(vk.Semaphore)0 &&
	   VULKAN_STATE.compute_timeline_value > 0 &&
	   VULKAN_STATE.queues.transfer != VULKAN_STATE.queues.compute {
		wait_semaphores[wait_count] = VULKAN_STATE.compute_timeline
		wait_values[wait_count] = VULKAN_STATE.compute_timeline_value
		wait_stages[wait_count] = {.TRANSFER}
		wait_count += 1
	}

	timeline_info := vk.TimelineSemaphoreSubmitInfo {
		sType                     = .TIMELINE_SEMAPHORE_SUBMIT_INFO,
		waitSemaphoreValueCount   = wait_count,
		pWaitSemaphoreValues      = &wait_values[0] if wait_count > 0 else nil,
		signalSemaphoreValueCount = 1,
		pSignalSemaphoreValues    = &signal_values[0],
	}

	command_buffers := [1]vk.CommandBuffer{transfer_cmd}

	submit_info := vk.SubmitInfo {
		sType                 = .SUBMIT_INFO,
		pNext                 = &timeline_info,
		waitSemaphoreCount    = wait_count,
		pWaitSemaphores       = &wait_semaphores[0] if wait_count > 0 else nil,
		pWaitDstStageMask     = &wait_stages[0] if wait_count > 0 else nil,
		commandBufferCount    = 1,
		pCommandBuffers       = &command_buffers[0],
		signalSemaphoreCount  = 1,
		pSignalSemaphores     = &signal_semaphores[0],
	}
	result := vk.QueueSubmit(VULKAN_STATE.transfer_queue, 1, &submit_info, {})
	if result != .SUCCESS {
		log.errorf("[BF_GPU/Vulkan] transfer QueueSubmit failed: %v", result)
		VULKAN_STATE.transfer_timeline_value -= 1
		return false
	}
	return true
}
vulkan_present :: proc(image_index: u32) -> vk.Result {
	if int(image_index) >= len(VULKAN_STATE.swapchain.render_finished) {
		log.errorf("[BF_GPU/Vulkan] present: image index %d out of range", image_index)
		return .ERROR_UNKNOWN
	}
	swapchains := [1]vk.SwapchainKHR{VULKAN_STATE.swapchain.handle}
	image_indices := [1]u32{image_index}
	wait_semaphores := [1]vk.Semaphore{VULKAN_STATE.swapchain.render_finished[image_index]}

	present_info := vk.PresentInfoKHR {
		sType              = .PRESENT_INFO_KHR,
		waitSemaphoreCount = 1,
		pWaitSemaphores    = &wait_semaphores[0],
		swapchainCount     = 1,
		pSwapchains        = &swapchains[0],
		pImageIndices      = &image_indices[0],
	}

	return vk.QueuePresentKHR(VULKAN_STATE.present_queue, &present_info)
}
vulkan_recreate_swapchain :: proc() -> bool {
	if VULKAN_STATE.device == nil do return false

	// A swapchain recreation is a rare, user-driven event — never steady
	// state. Timeline waits prove graphics/transfer submissions finished,
	// but they do NOT prove vkQueuePresentKHR consumed the per-image
	// render_finished semaphores. Destroying those semaphores (or the
	// swapchain's images) while a present is still pending is invalid and
	// crashes some drivers (observed: igvk64 access violation).
	//
	// vkDeviceWaitIdle is the only mechanism available here that also
	// drains the present queue. Stage 1's acceptance only forbids
	// _steady-state_ idle waits, so this resize-only use is in scope.
	// VK_KHR_present_wait (optional in the plan) is the replacement that
	// would let this become a present-id wait instead.
	vk.DeviceWaitIdle(VULKAN_STATE.device)

	vulkan_destroy_swapchain()

	if !vulkan_create_swapchain() do return false
	if !vulkan_create_swapchain_image_views() {
		vulkan_destroy_swapchain()
		return false
	}
	// Dependent resources (HDR target, depth, HiZ, framebuffers) are
	// recreated against the new swapchain extent via
	// vulkan_recreate_dependent_resources.
	vulkan_recreate_dependent_resources()
	window_clear_resize()

	log.infof(
		"[BF_GPU/Vulkan] Swapchain recreated: %dx%d",
		VULKAN_STATE.swapchain.extent.width,
		VULKAN_STATE.swapchain.extent.height,
	)
	VULKAN_STATE.swapchain_recreate_count += 1
	return true
}

// vulkan_recreate_dependent_resources is the swapchain-recreation hook
// for render targets whose lifetime is tied to the swapchain extent.
// The traditional depth attachment is rebuilt against the new extent;
// the traditional pipeline itself does not need to be rebuilt
// because dynamic rendering picks up the new colour format / depth
// view at record time.
vulkan_recreate_dependent_resources :: proc() {
	vulkan_traditional_recreate_depth_attachment()
	vulkan_hiz_recreate()
}
vulkan_wait_graphics_timeline :: proc(value: u64) -> bool {
	if value == 0 do return true

	semaphores := [1]vk.Semaphore{VULKAN_STATE.graphics_timeline}
	values := [1]u64{value}
	wait_info := vk.SemaphoreWaitInfo {
		sType          = .SEMAPHORE_WAIT_INFO,
		semaphoreCount = 1,
		pSemaphores    = &semaphores[0],
		pValues        = &values[0],
	}

	result := vk.WaitSemaphores(VULKAN_STATE.device, &wait_info, 0xFFFFFFFFFFFFFFFF)
	if result != .SUCCESS {
		log.errorf("[BF_GPU/Vulkan] vkWaitSemaphores failed: %v", result)
		return false
	}
	return true
}

// vulkan_wait_compute_timeline blocks until the compute timeline reaches
// `value`. Used before a frame slot's compute command buffer is reset: the
// graphics wait alone only implies compute completion when the graphics submit
// actually waited on it. A frame that failed after the compute submit (a
// graphics-submit error) leaves compute work pending, and resetting its
// command buffer then would be invalid.
vulkan_wait_compute_timeline :: proc(value: u64) -> bool {
	if value == 0 do return true
	if VULKAN_STATE.compute_timeline == cast(vk.Semaphore)0 do return true

	semaphores := [1]vk.Semaphore{VULKAN_STATE.compute_timeline}
	values := [1]u64{value}
	wait_info := vk.SemaphoreWaitInfo {
		sType          = .SEMAPHORE_WAIT_INFO,
		semaphoreCount = 1,
		pSemaphores    = &semaphores[0],
		pValues        = &values[0],
	}
	result := vk.WaitSemaphores(VULKAN_STATE.device, &wait_info, 0xFFFFFFFFFFFFFFFF)
	if result != .SUCCESS {
		log.errorf("[BF_GPU/Vulkan] compute vkWaitSemaphores failed: %v", result)
		return false
	}
	return true
}
vulkan_transition_swapchain_to_color_attachment :: proc(
	command_buffer: vk.CommandBuffer,
	image_index: u32,
) {
	swapchain := &VULKAN_STATE.swapchain

	// The acquire semaphore wait happens at COLOR_ATTACHMENT_OUTPUT, so the
	// layout transition must create its execution dependency at that stage.
	// An empty srcStageMask left the transition unsynchronized with
	// vkAcquireNextImageKHR (WRITE_AFTER_READ).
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
	swapchain := &VULKAN_STATE.swapchain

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
	swapchain := &VULKAN_STATE.swapchain

	vulkan_transition_swapchain_to_color_attachment(frame.command_buffer, image_index)

	// Swapchain formats are only fast-cleared for an all-0 / all-1 value;
	// a custom background colour would warn (BestPractices-ClearColor).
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
