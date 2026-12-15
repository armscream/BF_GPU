// BF_GPU/Vk_Vt_Feedback.odin
//
// Per-frame host-visible virtual-texture feedback buffer. Material shaders
// append (texture, mip, x, y) page requests to the slot the frame context points
// at; the host zeroes the header at frame start and samples the previous frame's
// slot after its submission completes. Mirrors the culling-stats host-visible
// pattern. Vt_Core parses the bytes; Vt_Streamer turns them into upload work.

package BF_GPU

import "core:log"
import "core:mem"
import vma "../../dependencies/odin-vma"
import vk "vendor:vulkan"

VT_FEEDBACK_CAPACITY :: 4096
VT_FEEDBACK_BYTES :: u32(VT_FEEDBACK_HEADER_BYTES + VT_FEEDBACK_CAPACITY * size_of(Vt_Feedback_Entry))

Vulkan_Vt_Feedback_Slot :: struct {
	buffer: Vulkan_Buffer,
	mapped: [^]u8,
}

Vulkan_Vt_Feedback_State :: struct {
	slots:       [MAX_FRAMES_IN_FLIGHT]Vulkan_Vt_Feedback_Slot,
	initialized: bool,
}

@(private)
VULKAN_VT_FEEDBACK_STATE: Vulkan_Vt_Feedback_State

// One-shot flag for the address log emitted when the loop is first published.
@(private)
VT_FB_ADDR_LOGGED: bool

// Failure is non-fatal: the address stays zero and the material shaders skip the
// append (BF_BUFFER_PRESENT gate).
vulkan_vt_feedback_init :: proc() -> bool {
	state := &VULKAN_VT_FEEDBACK_STATE
	if state.initialized do return true
	if BF_GPU_STATE.vulkan.device == nil || BF_GPU_STATE.vulkan.allocator == nil do return false

	for i in 0 ..< MAX_FRAMES_IN_FLIGHT {
		buf, ok := vulkan_create_buffer(
			vk.DeviceSize(VT_FEEDBACK_BYTES),
			{.STORAGE_BUFFER, .SHADER_DEVICE_ADDRESS},
			.CPU_ONLY,
		)
		if !ok {
			log.errorf("[BF_GPU/VT] feedback buffer %d creation failed", i)
			vulkan_vt_feedback_shutdown()
			return false
		}
		mapped: rawptr
		if vma.MapMemory(BF_GPU_STATE.vulkan.allocator, buf.allocation, &mapped) != .SUCCESS || mapped == nil {
			log.errorf("[BF_GPU/VT] feedback buffer %d map failed", i)
			vulkan_destroy_buffer_now(&buf)
			vulkan_vt_feedback_shutdown()
			return false
		}
		mem_ptr := cast([^]u8)mapped
		mem.set(rawptr(mem_ptr), 0, int(VT_FEEDBACK_BYTES))
		state.slots[i] = Vulkan_Vt_Feedback_Slot {buffer = buf, mapped = mem_ptr}
		// Set the capacity directly (clear() early-returns until initialized).
		hdr := cast(^Vt_Feedback_Header)mem_ptr
		hdr.count = 0
		hdr.capacity = VT_FEEDBACK_CAPACITY
		hdr.reserved = 0
	}
	state.initialized = true
	log.info("[BF_GPU/VT] feedback buffers ready (host-visible, per frame in flight)")
	return true
}

vulkan_vt_feedback_shutdown :: proc() {
	state := &VULKAN_VT_FEEDBACK_STATE
	for &slot in state.slots {
		if slot.mapped != nil && slot.buffer.allocation != nil && BF_GPU_STATE.vulkan.allocator != nil {
			vma.UnmapMemory(BF_GPU_STATE.vulkan.allocator, slot.buffer.allocation)
		}
		if slot.buffer.buffer != {} {
			vulkan_destroy_buffer_now(&slot.buffer)
		}
		slot = {}
	}
	state^ = {}
}

vulkan_vt_feedback_addr :: proc(slot: int) -> u64 {
	state := &VULKAN_VT_FEEDBACK_STATE
	if !state.initialized || slot < 0 || slot >= MAX_FRAMES_IN_FLIGHT do return 0
	return u64(state.slots[slot].buffer.device_address)
}

// vulkan_vt_feedback_clear resets the count and reserved words, preserving the
// capacity the shader reads.
vulkan_vt_feedback_clear :: proc(slot: int) {
	state := &VULKAN_VT_FEEDBACK_STATE
	if !state.initialized || slot < 0 || slot >= MAX_FRAMES_IN_FLIGHT do return
	mapped := state.slots[slot].mapped
	if mapped == nil do return
	hdr := cast(^Vt_Feedback_Header)mapped
	hdr.count = 0
	hdr.capacity = VT_FEEDBACK_CAPACITY
	hdr.reserved = 0
}

// vulkan_vt_feedback_sample returns the slot's bytes; call only after that slot's
// submission completed. The returned slice points into the mapped allocation.
vulkan_vt_feedback_sample :: proc(slot: int) -> []u8 {
	state := &VULKAN_VT_FEEDBACK_STATE
	if !state.initialized || slot < 0 || slot >= MAX_FRAMES_IN_FLIGHT do return nil
	mapped := state.slots[slot].mapped
	if mapped == nil do return nil
	return mapped[:int(VT_FEEDBACK_BYTES)]
}
