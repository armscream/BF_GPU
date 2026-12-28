// BF_GPU/Frame_Recorder.odin
//
// Frame_Recorder owns the frame's pass order, the per-pass debug labels /
// timestamps and the synchronization2 barriers between passes. Pass bodies
// keep the transitions they own; the recorder only inserts frame-level
// dependencies. The pass list is plain data, so tests can assert order
// without a live device.

package BF_GPU

import "core:log"
import "core:time"
import vk "vendor:vulkan"

// FRAME_RECORDER_MAX_PASSES bounds the fixed pass table.
//
// The Hi-Z depth-prepass path records the culling + compaction chain twice and
// adds a prepass, so the table needs headroom over the old 16.
FRAME_RECORDER_MAX_PASSES :: 96

// FRAME_RECORDER_MAX_RESOURCE_REFS bounds the reads / writes declared by a
// single pass. Declarations describe intent for diagnostics only.
FRAME_RECORDER_MAX_RESOURCE_REFS :: 32

// Phase controls when a pass runs relative to the frame timing scope. Post
// passes run after the frame label is closed and Submit_End is written.
Frame_Pass_Phase :: enum u8 {
	Frame,
	Post,
}

// Frame_Queue names the queue a pass is declared on. Only a leading run of
// compute passes is split onto the compute queue; once a graphics pass is
// declared the remaining passes stay on the graphics buffer.
Frame_Queue :: enum u8 {
	Graphics,
	Compute,
	Transfer,
}

// Frame_Sync_After names the frame-level dependency inserted after a pass.
// The narrow helpers below are the only implementation of these edges.
Frame_Sync_After :: enum u8 {
	None,
	Compute_To_Graphics,
	Graphics_To_Compute,
}

Frame_Resource_Kind :: enum u8 {
	Image,
	Buffer,
}

// Frame_Resource_Ref is a resource plus the state the declaring pass expects.
// The image / buffer fields are mutually exclusive based on `kind`.
Frame_Resource_Ref :: struct {
	kind:   Frame_Resource_Kind,
	image:  vk.Image,
	buffer: vk.Buffer,
	// Image subresources this declaration covers.
	aspect: vk.ImageAspectFlags,
	layout: vk.ImageLayout,
	// Stages / accesses the declaring pass performs on the resource.
	stage:  vk.PipelineStageFlags2,
	access: vk.AccessFlags2,
}

frame_image_ref :: proc(
	image: vk.Image,
	aspect: vk.ImageAspectFlags,
	layout: vk.ImageLayout,
	stage: vk.PipelineStageFlags2,
	access: vk.AccessFlags2,
) -> Frame_Resource_Ref {
	return Frame_Resource_Ref {
		kind = .Image,
		image = image,
		aspect = aspect,
		layout = layout,
		stage = stage,
		access = access,
	}
}

frame_buffer_ref :: proc(
	buffer: vk.Buffer,
	stage: vk.PipelineStageFlags2,
	access: vk.AccessFlags2,
) -> Frame_Resource_Ref {
	return Frame_Resource_Ref {
		kind = .Buffer,
		buffer = buffer,
		stage = stage,
		access = access,
	}
}

// Frame_Pass_Record is a pass's recording body. The recorder supplies the
// command buffer and the frame arguments through the recorder itself.
Frame_Pass_Record :: proc(recorder: ^Frame_Recorder) -> bool

// Frame_Pass_Desc is one declared pass. `name` is a static cstring so pass
// descriptors can be built every frame without allocating.
Frame_Pass_Desc :: struct {
	name:        cstring,
	queue:       Frame_Queue,
	phase:       Frame_Pass_Phase,
	sync_after:  Frame_Sync_After,
	reads:       [FRAME_RECORDER_MAX_RESOURCE_REFS]Frame_Resource_Ref,
	read_count:  int,
	writes:      [FRAME_RECORDER_MAX_RESOURCE_REFS]Frame_Resource_Ref,
	write_count: int,
	record:      Frame_Pass_Record,
	timer:       Timer_Slot,
	timer_valid: bool,
	// view_index selects the split-view pane for per-pane pass bodies.
	view_index:  u32,
	// record_ns is the CPU time of the pass record body on its last run.
	record_ns:   u64,
}

frame_pass_read :: proc(pass: ^Frame_Pass_Desc, ref: Frame_Resource_Ref) {
	if pass.read_count >= FRAME_RECORDER_MAX_RESOURCE_REFS {
		log.warnf("[BF_GPU/Frame_Recorder] pass '%s' exceeded read declaration limit", string(pass.name))
		return
	}
	pass.reads[pass.read_count] = ref
	pass.read_count += 1
}

frame_pass_write :: proc(pass: ^Frame_Pass_Desc, ref: Frame_Resource_Ref) {
	if pass.write_count >= FRAME_RECORDER_MAX_RESOURCE_REFS {
		log.warnf("[BF_GPU/Frame_Recorder] pass '%s' exceeded write declaration limit", string(pass.name))
		return
	}
	pass.writes[pass.write_count] = ref
	pass.write_count += 1
}

Frame_Recorder :: struct {
	cmd:         vk.CommandBuffer,
	// compute_cmd is non-zero when the frame may record its leading compute
	// segment onto the dedicated compute queue. Submitting it is the frame
	// loop's job; the recorder only chooses the command buffer per pass.
	compute_cmd: vk.CommandBuffer,
	frame:       ^Vulkan_Frame,
	ctx:         ^Frame_Context_State,
	gpu:         ^GPU_Scene,
	image_index: u32,

	passes:     [FRAME_RECORDER_MAX_PASSES]Frame_Pass_Desc,
	pass_count: int,
	begun:      bool,
	failed:     cstring,
	// compute_segment_open is true while every declared pass so far resolved
	// to the compute queue. The first graphics pass closes it permanently.
	compute_segment_open: bool,
	// compute_used reports whether at least one pass was recorded into
	// compute_cmd this frame, which is what makes the submission worthwhile.
	compute_used: bool,
	// recording_compute is true while a pass body runs against compute_cmd.
	// Pass bodies read it to pick the queue-compatible variant of their
	// barriers (see render_record_upload).
	recording_compute: bool,
	current_view_index: u32,
	// passes_recorded counts the pass bodies run this frame; record_total_ns
	// sums their CPU record time (diagnostics snapshot in diag_record_record_passes).
	passes_recorded:    int,
	record_total_ns:    u64,
}

// FRAME_RECORDER is the single per-frame recorder. It is package state (not
// a stack local) because the pass table is large and the frame path runs on
// BF_DAG worker threads with modest stacks.
FRAME_RECORDER: Frame_Recorder

// frame_recorder_begin resets the pass table, stores the frame arguments and
// opens the frame debug label / Begin timestamp.
frame_recorder_begin :: proc(
	recorder: ^Frame_Recorder,
	cmd: vk.CommandBuffer,
	frame: ^Vulkan_Frame,
	ctx: ^Frame_Context_State,
	gpu: ^GPU_Scene,
	image_index: u32,
	compute_cmd: vk.CommandBuffer = {},
) {
	recorder.cmd = cmd
	recorder.compute_cmd = compute_cmd
	recorder.frame = frame
	recorder.ctx = ctx
	recorder.gpu = gpu
	recorder.image_index = image_index
	recorder.pass_count = 0
	recorder.failed = nil
	recorder.begun = true
	recorder.compute_segment_open = compute_cmd != {}
	recorder.compute_used = false
	recorder.recording_compute = false
	recorder.passes_recorded = 0
	recorder.record_total_ns = 0

	vulkan_diag_begin_frame_label(cmd, "BF_GPU.Frame")
	vulkan_diag_write_timestamp(cmd, .Begin)
}

// frame_recorder_resolve_queue is the pure queue decision behind
// frame_recorder_add_pass. Split out so the leading-compute-segment rule is
// testable without a device.
frame_recorder_resolve_queue :: proc(
	declared: Frame_Queue,
	compute_available: bool,
	segment_open: bool,
) -> Frame_Queue {
	if declared == .Compute && compute_available && segment_open do return .Compute
	return .Graphics
}

// frame_recorder_add_pass appends a pass; insertion order is execution order.
// A compute pass falls back to graphics when no compute target is usable or a
// graphics pass already ran. Returns false only when the table is full.
frame_recorder_add_pass :: proc(recorder: ^Frame_Recorder, pass_desc: Frame_Pass_Desc) -> bool {
	if !recorder.begun do return false

	pass := pass_desc
	pass.record_ns = 0
	resolved := frame_recorder_resolve_queue(
		pass.queue,
		recorder.compute_cmd != {},
		recorder.compute_segment_open,
	)
	if pass.queue == .Compute && resolved != .Compute {
		// No usable compute target (no dedicated queue, async compute off, or a
		// graphics pass already ran). Pass bodies are queue-agnostic, so running
		// them on graphics is always correct.
		log.debugf(
			"[BF_GPU/Frame_Recorder] pass '%s' declared Compute but records on graphics",
			string(pass.name),
		)
	}
	pass.queue = resolved
	if resolved != .Compute do recorder.compute_segment_open = false

	if recorder.pass_count >= FRAME_RECORDER_MAX_PASSES {
		log.errorf("[BF_GPU/Frame_Recorder] pass table full (%d)", FRAME_RECORDER_MAX_PASSES)
		return false
	}
	recorder.passes[recorder.pass_count] = pass
	recorder.pass_count += 1
	return true
}

// frame_recorder_execute runs the in-frame passes in insertion order. A pass
// failure aborts the frame; the caller then skips end / submit so the
// command buffer is discarded by the next reset.
frame_recorder_execute :: proc(recorder: ^Frame_Recorder) -> bool {
	if !recorder.begun do return false

	for i in 0 ..< recorder.pass_count {
		pass := &recorder.passes[i]
		if pass.phase != .Frame do continue
		if !frame_recorder_run_pass(recorder, pass) do return false
		if pass.queue == .Compute do recorder.compute_used = true
	}
	return true
}

// frame_recorder_compute_used reports whether this frame recorded any pass
// into the compute command buffer. The frame loop submits the compute buffer
// and makes graphics wait on it only when this is true.
frame_recorder_compute_used :: proc(recorder: ^Frame_Recorder) -> bool {
	return recorder.begun && recorder.compute_used
}

// frame_recorder_command_buffer returns the command buffer the running pass
// records into, keeping pass bodies queue-agnostic.
frame_recorder_command_buffer :: proc(recorder: ^Frame_Recorder) -> vk.CommandBuffer {
	if recorder.recording_compute do return recorder.compute_cmd
	return recorder.cmd
}

// frame_recorder_end closes the frame label, writes Submit_End and runs the
// post-phase passes (the one-shot capture copy). This ordering keeps Submit_End
// after every in-frame pass and before the capture readback.
frame_recorder_end :: proc(recorder: ^Frame_Recorder) -> bool {
	if !recorder.begun do return false

	vulkan_diag_end_frame_label(recorder.cmd)
	vulkan_diag_write_timestamp(recorder.cmd, .Submit_End)

	for i in 0 ..< recorder.pass_count {
		pass := &recorder.passes[i]
		if pass.phase != .Post do continue
		if !frame_recorder_run_pass(recorder, pass) do return false
	}

	recorder.begun = false
	return true
}

// frame_recorder_pass exposes the recorded order without a device, so pass
// sequencing is testable as plain data.
frame_recorder_pass :: proc(recorder: ^Frame_Recorder, index: int) -> ^Frame_Pass_Desc {
	if index < 0 || index >= recorder.pass_count do return nil
	return &recorder.passes[index]
}

@(private)
frame_recorder_run_pass :: proc(recorder: ^Frame_Recorder, pass: ^Frame_Pass_Desc) -> bool {
	target := recorder.cmd
	recorder.recording_compute = false
	recorder.current_view_index = pass.view_index
	if pass.queue == .Compute && recorder.compute_cmd != {} {
		target = recorder.compute_cmd
		recorder.recording_compute = true
	}

	has_label := pass.name != nil
	if has_label do vulkan_diag_begin_frame_label(target, pass.name)

	ok := true
	if pass.record != nil {
		record_begin := time.tick_now()
		ok = pass.record(recorder)
		pass.record_ns = u64(time.duration_nanoseconds(time.tick_since(record_begin)))
		recorder.record_total_ns += pass.record_ns
		recorder.passes_recorded += 1
	}
	if ok {
		// Cross-queue edges are carried by the compute submission's timeline
		// semaphore; an in-buffer barrier would have to name graphics-only
		// stages, which a compute-only family rejects.
		if !recorder.recording_compute {
			frame_recorder_apply_sync(recorder.cmd, pass.sync_after)
		}
	}

	if has_label do vulkan_diag_end_frame_label(target)

	if !ok {
		recorder.failed = pass.name
		if pass.name != nil {
			log.errorf("[BF_GPU/Frame_Recorder] pass '%s' failed", string(pass.name))
		}
		return false
	}

	// Timestamp queries are written into a per-frame-slot pool that the
	// diagnostics compares across passes. Timestamps are only comparable
	// within one queue, so a compute-queue pass does not write its click; the
	// slot is reset instead so a stale value cannot be reported as current.
	if pass.timer_valid {
		if recorder.recording_compute {
			vulkan_diag_reset_timestamp(target, pass.timer)
		} else {
			vulkan_diag_write_timestamp(target, pass.timer)
		}
	}
	recorder.recording_compute = false
	return true
}

@(private)
frame_recorder_apply_sync :: proc(cmd: vk.CommandBuffer, sync: Frame_Sync_After) {
	switch sync {
	case .None:
	case .Compute_To_Graphics:
		frame_recorder_compute_to_graphics_barrier(cmd)
	case .Graphics_To_Compute:
		frame_recorder_graphics_to_compute_barrier(cmd)
	}
}

//* Barrier helpers

// frame_recorder_image_barrier inserts one narrow image transition. Callers
// pass the exact subresource range and the source / destination stages the
// boundary needs; there is no implicit ALL_COMMANDS widening.
frame_recorder_image_barrier :: proc(
	cmd: vk.CommandBuffer,
	image: vk.Image,
	range: vk.ImageSubresourceRange,
	old_layout, new_layout: vk.ImageLayout,
	src_stage: vk.PipelineStageFlags2,
	src_access: vk.AccessFlags2,
	dst_stage: vk.PipelineStageFlags2,
	dst_access: vk.AccessFlags2,
) {
	if cmd == {} || image == {} do return

	vulkan_image_barrier(
		cmd,
		image,
		src_stage,
		src_access,
		dst_stage,
		dst_access,
		old_layout,
		new_layout,
		range.aspectMask,
		range.baseMipLevel,
		range.levelCount,
		range.baseArrayLayer,
		range.layerCount,
	)
}

// frame_recorder_buffer_barrier inserts one buffer range barrier. `size == 0`
// means VK_WHOLE_SIZE; prefer explicit offsets / sizes at call sites.
frame_recorder_buffer_barrier :: proc(
	cmd: vk.CommandBuffer,
	buffer: vk.Buffer,
	offset: vk.DeviceSize,
	size: vk.DeviceSize,
	src_stage: vk.PipelineStageFlags2,
	src_access: vk.AccessFlags2,
	dst_stage: vk.PipelineStageFlags2,
	dst_access: vk.AccessFlags2,
) {
	if cmd == {} || buffer == {} do return

	barrier := vk.BufferMemoryBarrier2 {
		sType               = .BUFFER_MEMORY_BARRIER_2,
		srcStageMask        = src_stage,
		srcAccessMask       = src_access,
		dstStageMask        = dst_stage,
		dstAccessMask       = dst_access,
		srcQueueFamilyIndex = vk.QUEUE_FAMILY_IGNORED,
		dstQueueFamilyIndex = vk.QUEUE_FAMILY_IGNORED,
		buffer              = buffer,
		offset              = offset,
		size                = size,
	}
	dep := vk.DependencyInfo {
		sType                    = .DEPENDENCY_INFO,
		bufferMemoryBarrierCount = 1,
		pBufferMemoryBarriers    = &barrier,
	}
	vk.CmdPipelineBarrier2(cmd, &dep)
}

// frame_recorder_compute_to_graphics_barrier makes compute writes (culling,
// Morton, Hi-Z) visible to indirect draws and the vertex / fragment stages.
frame_recorder_compute_to_graphics_barrier :: proc(cmd: vk.CommandBuffer) {
	barrier := vk.MemoryBarrier2 {
		sType         = .MEMORY_BARRIER_2,
		srcStageMask  = {.COMPUTE_SHADER},
		srcAccessMask = {.SHADER_WRITE},
		dstStageMask  = {.DRAW_INDIRECT, .VERTEX_SHADER, .FRAGMENT_SHADER},
		dstAccessMask = {.SHADER_READ, .INDIRECT_COMMAND_READ},
	}
	dep := vk.DependencyInfo {
		sType              = .DEPENDENCY_INFO,
		memoryBarrierCount = 1,
		pMemoryBarriers    = &barrier,
	}
	vk.CmdPipelineBarrier2(cmd, &dep)
}

// frame_recorder_graphics_to_compute_barrier makes render-target writes
// visible to a following compute pass (depth sampling, post processing).
frame_recorder_graphics_to_compute_barrier :: proc(cmd: vk.CommandBuffer) {
	barrier := vk.MemoryBarrier2 {
		sType         = .MEMORY_BARRIER_2,
		srcStageMask  = {.COLOR_ATTACHMENT_OUTPUT, .EARLY_FRAGMENT_TESTS, .LATE_FRAGMENT_TESTS},
		srcAccessMask = {.COLOR_ATTACHMENT_WRITE, .DEPTH_STENCIL_ATTACHMENT_WRITE},
		dstStageMask  = {.COMPUTE_SHADER},
		dstAccessMask = {.SHADER_READ},
	}
	dep := vk.DependencyInfo {
		sType              = .DEPENDENCY_INFO,
		memoryBarrierCount = 1,
		pMemoryBarriers    = &barrier,
	}
	vk.CmdPipelineBarrier2(cmd, &dep)
}
