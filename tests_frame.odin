// CPU-only tests for the Frame_Recorder queue split; the leading-compute-segment
// rule is pinned here, real device behaviour by capture + validation.

package BF_GPU

import "core:testing"
import vk "vendor:vulkan"

@(test)
frame_recorder_compute_passes_need_a_target :: proc(t: ^testing.T) {
	// No compute command buffer: every declaration resolves to graphics.
	testing.expect_value(t, frame_recorder_resolve_queue(.Compute, false, true), Frame_Queue.Graphics)
	testing.expect_value(t, frame_recorder_resolve_queue(.Graphics, false, true), Frame_Queue.Graphics)
	testing.expect_value(t, frame_recorder_resolve_queue(.Transfer, false, true), Frame_Queue.Graphics)
}

@(test)
frame_recorder_compute_only_leads_the_frame :: proc(t: ^testing.T) {
	// With a target the leading run resolves to compute.
	testing.expect_value(t, frame_recorder_resolve_queue(.Compute, true, true), Frame_Queue.Compute)
	// A closed segment falls back because the two buffers submit as
	// compute-then-graphics.
	testing.expect_value(t, frame_recorder_resolve_queue(.Compute, true, false), Frame_Queue.Graphics)
}

@(test)
frame_recorder_add_pass_closes_the_segment_on_graphics :: proc(t: ^testing.T) {
	recorder := new(Frame_Recorder)
	defer free(recorder)
	recorder.begun = true
	recorder.compute_cmd = vk.CommandBuffer(rawptr(uintptr(1)))
	recorder.compute_segment_open = true

	first := Frame_Pass_Desc{name = "first", queue = .Compute}
	testing.expect(t, frame_recorder_add_pass(recorder, first))
	testing.expect_value(t, frame_recorder_pass(recorder, 0).queue, Frame_Queue.Compute)
	testing.expect(t, recorder.compute_segment_open)

	graphics := Frame_Pass_Desc{name = "graphics", queue = .Graphics}
	testing.expect(t, frame_recorder_add_pass(recorder, graphics))
	testing.expect(t, !recorder.compute_segment_open)

	late := Frame_Pass_Desc{name = "late", queue = .Compute}
	testing.expect(t, frame_recorder_add_pass(recorder, late))
	testing.expect_value(t, frame_recorder_pass(recorder, 2).queue, Frame_Queue.Graphics)
}

@(test)
frame_context_swaps_per_slot_buffers :: proc(t: ^testing.T) {
	ctx := Frame_Context_State{}
	ctx.buffers[Gpu_Buffer_Kind.Transform_Pool] = Gpu_Buffer_Entry{handle = Gpu_Buffer_Handle(1)}
	ctx.buffers_other[Gpu_Buffer_Kind.Transform_Pool] = Gpu_Buffer_Entry{handle = Gpu_Buffer_Handle(2)}
	ctx.buffers[Gpu_Buffer_Kind.Exposure_State] = Gpu_Buffer_Entry{handle = Gpu_Buffer_Handle(3)}
	ctx.buffers_other[Gpu_Buffer_Kind.Exposure_State] = Gpu_Buffer_Entry{handle = Gpu_Buffer_Handle(4)}

	frame_context_swap_slot_buffers(&ctx)
	testing.expect_value(t, ctx.buffers[Gpu_Buffer_Kind.Transform_Pool].handle, Gpu_Buffer_Handle(2))
	testing.expect_value(t, ctx.buffers_other[Gpu_Buffer_Kind.Transform_Pool].handle, Gpu_Buffer_Handle(1))
	// The exposure pair is graphics-only and must keep its cross-frame
	// adaptation state, so the swap leaves it in place.
	testing.expect_value(t, ctx.buffers[Gpu_Buffer_Kind.Exposure_State].handle, Gpu_Buffer_Handle(3))
	testing.expect_value(t, ctx.buffers_other[Gpu_Buffer_Kind.Exposure_State].handle, Gpu_Buffer_Handle(4))

	frame_context_swap_slot_buffers(&ctx)
	testing.expect_value(t, ctx.buffers[Gpu_Buffer_Kind.Transform_Pool].handle, Gpu_Buffer_Handle(1))
}

@(test)
uma_buffer_host_ptr_respects_arena_offset_and_bounds :: proc(t: ^testing.T) {
	backing: [96]u8
	arena := GPU_Arena{mapped = rawptr(&backing[0])}
	entry := Vulkan_Buffer {
		arena        = &arena,
		arena_offset = 16,
		arena_size   = 32,
		size         = 32,
		mapped       = rawptr(&backing[0]),
	}
	// Arena handles address arena.mapped + arena_offset, not their own mapped.
	p := vulkan_buffer_host_ptr(&entry, 8, 16)
	testing.expect(t, p == rawptr(&backing[24]))
	testing.expect(t, vulkan_buffer_host_ptr(&entry, 0, 32) != nil)
	testing.expect(t, vulkan_buffer_host_ptr(&entry, 17, 16) == nil)
	testing.expect(t, vulkan_buffer_host_ptr(&entry, 32, 1) == nil)

	own_backing: [16]u8
	own := Vulkan_Buffer{mapped = rawptr(&own_backing[0]), size = 16}
	testing.expect(t, vulkan_buffer_host_ptr(&own, 4, 8) == rawptr(&own_backing[4]))
	testing.expect(t, vulkan_buffer_host_ptr(&own, 8, 9) == nil)
	testing.expect(t, vulkan_buffer_host_ptr(&Vulkan_Buffer{}, 0, 1) == nil)
}

@(test)
gpu_buffer_duplication_policy :: proc(t: ^testing.T) {
	testing.expect(t, gpu_buffer_is_per_slot(Gpu_Buffer_Kind.Transform_Pool))
	testing.expect(t, gpu_buffer_is_per_slot(Gpu_Buffer_Kind.Global_Indirect_Command))
	testing.expect(t, gpu_buffer_is_per_slot(Gpu_Buffer_Kind.Frame_Global_Context))
	testing.expect(t, gpu_buffer_is_per_slot(Gpu_Buffer_Kind.Skin_Model))
	testing.expect(t, gpu_buffer_is_per_slot(Gpu_Buffer_Kind.Skin_Palette))
	testing.expect(t, !gpu_buffer_is_per_slot(Gpu_Buffer_Kind.Exposure_Histogram))
	testing.expect(t, !gpu_buffer_is_per_slot(Gpu_Buffer_Kind.Exposure_State))
}

@(test)
frame_context_refresh_maps_skin_model_address :: proc(t: ^testing.T) {
	ctx := Frame_Context_State{}
	ctx.buffers[Gpu_Buffer_Kind.Material_Pool] = Gpu_Buffer_Entry{device_addr = 0x1111}
	ctx.buffers[Gpu_Buffer_Kind.Skin_Model] = Gpu_Buffer_Entry{device_addr = 0x2222}
	refresh_frame_addresses(&ctx)
	testing.expect_value(t, ctx.frame_ctx.material_buffer_addr, u64(0x1111))
	testing.expect_value(t, ctx.frame_ctx.skin_model_buffer_addr, u64(0x2222))
}

@(test)
hiz_pyramids_are_per_frame_slot :: proc(t: ^testing.T) {
	slot0 := vulkan_hiz_slot_at(0)
	slot1 := vulkan_hiz_slot_at(1)
	testing.expect(t, slot0 != nil && slot1 != nil)
	testing.expect(t, slot0 != slot1)
	testing.expect(t, vulkan_hiz_slot_at(-1) == nil)
	testing.expect(t, vulkan_hiz_slot_at(MAX_FRAMES_IN_FLIGHT) == nil)

	previous := BF_GPU_STATE.vulkan.frame_index
	defer BF_GPU_STATE.vulkan.frame_index = previous
	BF_GPU_STATE.vulkan.frame_index = 0
	testing.expect(t, vulkan_hiz_slot() == slot0)
	BF_GPU_STATE.vulkan.frame_index = 1 % MAX_FRAMES_IN_FLIGHT
	testing.expect(t, vulkan_hiz_slot() == slot1)
}
