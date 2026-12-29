// BF_GPU/Vk_Param_Scratch.odin
//
// Per-frame host-visible, device-addressable scratch memory for pass parameter
// blocks. Push constants on AMD best practices should stay within 13 DWORDs
// including descriptor sets; larger blocks are written here once per record and
// referenced from an 8-byte push constant instead.
//
// Slots are reset once the previous submission for that frame slot completed
// (same point as the upload ring reset), so CPU writes never race the GPU.

package BF_GPU

import "core:log"
import "core:mem"
import vma "../../dependencies/odin-vma"
import vk "vendor:vulkan"

PARAM_SCRATCH_SLOT_BYTES :: u64(1024 * 1024)

@(private)
Param_Scratch_Slot :: struct {
	buffer: Vulkan_Buffer,
	cursor: u64,
}

@(private)
Param_Scratch_State :: struct {
	slots:       [MAX_FRAMES_IN_FLIGHT]Param_Scratch_Slot,
	initialized: bool,
}

@(private)
VULKAN_PARAM_SCRATCH: Param_Scratch_State

vulkan_param_scratch_init :: proc() -> bool {
	state := &VULKAN_PARAM_SCRATCH
	if state.initialized do return true
	if BF_GPU_STATE.vulkan.allocator == nil do return false
	for i in 0 ..< MAX_FRAMES_IN_FLIGHT {
		buf, ok := vulkan_create_buffer(
			vk.DeviceSize(PARAM_SCRATCH_SLOT_BYTES),
			{.STORAGE_BUFFER, .SHADER_DEVICE_ADDRESS},
			.CPU_TO_GPU,
			true,
		)
		if !ok || buf.mapped == nil || buf.device_address == 0 {
			if ok do vulkan_destroy_buffer_now(&buf)
			vulkan_param_scratch_shutdown()
			log.error("[BF_GPU/Vulkan] param scratch buffer creation failed")
			return false
		}
		state.slots[i].buffer = buf
		state.slots[i].cursor = 0
	}
	state.initialized = true
	return true
}

vulkan_param_scratch_shutdown :: proc() {
	state := &VULKAN_PARAM_SCRATCH
	for i in 0 ..< MAX_FRAMES_IN_FLIGHT {
		if state.slots[i].buffer.buffer != {} {
			vulkan_destroy_buffer_now(&state.slots[i].buffer)
		}
		state.slots[i].cursor = 0
	}
	state.initialized = false
}

vulkan_param_scratch_reset_slot :: proc(slot: u32) {
	state := &VULKAN_PARAM_SCRATCH
	if !state.initialized || slot >= MAX_FRAMES_IN_FLIGHT do return
	state.slots[slot].cursor = 0
}

// vulkan_param_scratch_copy reserves aligned space in the current frame slot,
// copies `size` bytes from `data`, flushes, and returns the device address.
vulkan_param_scratch_copy :: proc(data: rawptr, size: int, alignment: u64 = 16) -> (u64, bool) {
	state := &VULKAN_PARAM_SCRATCH
	if !state.initialized || data == nil || size <= 0 do return 0, false
	slot_index := int(BF_GPU_STATE.vulkan.frame_index) % MAX_FRAMES_IN_FLIGHT
	if slot_index < 0 || slot_index >= MAX_FRAMES_IN_FLIGHT do return 0, false
	slot := &state.slots[slot_index]
	if slot.buffer.buffer == {} || slot.buffer.mapped == nil do return 0, false

	align := max(alignment, 1)
	offset := (slot.cursor + align - 1) & ~(align - 1)
	if offset + u64(size) > PARAM_SCRATCH_SLOT_BYTES {
		log.errorf(
			"[BF_GPU/Vulkan] param scratch overflow: need %d bytes at %d (slot %d)",
			size, offset, slot_index,
		)
		return 0, false
	}
	slot.cursor = offset + u64(size)
	dst := rawptr(uintptr(slot.buffer.mapped) + uintptr(offset))
	mem.copy(dst, data, size)
	_ = vma.FlushAllocation(
		BF_GPU_STATE.vulkan.allocator,
		slot.buffer.allocation,
		vk.DeviceSize(offset),
		vk.DeviceSize(size),
	)
	return u64(slot.buffer.device_address) + offset, true
}

// Writes a parameter block into scratch and pushes its 8-byte device address.
vulkan_push_scratch_params :: proc(
	cmd: vk.CommandBuffer,
	layout: vk.PipelineLayout,
	stages: vk.ShaderStageFlags,
	data: rawptr,
	size: int,
) -> bool {
	addr, ok := vulkan_param_scratch_copy(data, size)
	if !ok do return false
	vk.CmdPushConstants(cmd, layout, stages, 0, u32(size_of(u64)), &addr)
	return true
}
