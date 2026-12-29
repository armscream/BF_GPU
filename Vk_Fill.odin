// BF_GPU/Vk_Fill.odin
//
// Non-legacy buffer fill. vkCmdFillBuffer is a legacy command on Vulkan 1.4;
// its replacement vkCmdFillMemoryKHR needs VK_KHR_device_address_commands,
// which is not exposed by every driver. A transfer copy from a persistent
// pattern buffer works everywhere and stays on the transfer stage, so callers
// keep the same TRANSFER_WRITE barriers.

package BF_GPU

import "core:log"
import vma "../../dependencies/odin-vma"
import vk "vendor:vulkan"

// Largest fill the engine issues is the Morton sentinel clear (32 KiB).
FILL_SOURCE_BYTES :: vk.DeviceSize(32 * 1024)

@(private)
Vulkan_Fill_State :: struct {
	zero:        Vulkan_Buffer,
	ones:        Vulkan_Buffer,
	initialized: bool,
}

@(private)
VULKAN_FILL_STATE: Vulkan_Fill_State

@(private)
vulkan_fill_pattern_buffer :: proc(value: u32) -> (Vulkan_Buffer, bool) {
	buf, ok := vulkan_create_buffer(FILL_SOURCE_BYTES, {.TRANSFER_SRC}, .CPU_TO_GPU, true)
	if !ok || buf.mapped == nil {
		if ok do vulkan_destroy_buffer_now(&buf)
		return {}, false
	}
	words := cast([^]u32)buf.mapped
	for i in 0 ..< int(FILL_SOURCE_BYTES / size_of(u32)) {
		words[i] = value
	}
	_ = vma.FlushAllocation(
		BF_GPU_STATE.vulkan.allocator,
		buf.allocation,
		0,
		vk.DeviceSize(vk.WHOLE_SIZE),
	)
	return buf, true
}

// vulkan_fill_init creates the zero/0xFFFFFFFF pattern sources and publishes
// their initial host writes to the transfer stage.
vulkan_fill_init :: proc() -> bool {
	state := &VULKAN_FILL_STATE
	if state.initialized do return true
	if BF_GPU_STATE.vulkan.allocator == nil do return false

	zero, zero_ok := vulkan_fill_pattern_buffer(0)
	if !zero_ok {
		log.error("[BF_GPU/Vulkan] fill source (zero) creation failed")
		return false
	}
	state.zero = zero
	ones, ones_ok := vulkan_fill_pattern_buffer(0xFFFFFFFF)
	if !ones_ok {
		vulkan_destroy_buffer_now(&state.zero)
		log.error("[BF_GPU/Vulkan] fill source (pattern) creation failed")
		return false
	}
	state.ones = ones

	pool := vulkan_asset_upload_pool()
	if pool == {} {
		vulkan_fill_shutdown()
		return false
	}
	cmd: vk.CommandBuffer
	alloc_info := vk.CommandBufferAllocateInfo {
		sType              = .COMMAND_BUFFER_ALLOCATE_INFO,
		commandPool        = pool,
		level              = .PRIMARY,
		commandBufferCount = 1,
	}
	if vk.AllocateCommandBuffers(BF_GPU_STATE.vulkan.device, &alloc_info, &cmd) != .SUCCESS {
		vulkan_fill_shutdown()
		return false
	}
	defer vk.FreeCommandBuffers(BF_GPU_STATE.vulkan.device, pool, 1, &cmd)
	if !vulkan_begin_command_buffer(cmd) {
		vulkan_fill_shutdown()
		return false
	}
	barrier := vk.MemoryBarrier2 {
		sType         = .MEMORY_BARRIER_2,
		srcStageMask  = {.HOST},
		srcAccessMask = {.HOST_WRITE},
		dstStageMask  = {.TRANSFER},
		dstAccessMask = {.TRANSFER_READ},
	}
	dep := vk.DependencyInfo {
		sType              = .DEPENDENCY_INFO,
		memoryBarrierCount = 1,
		pMemoryBarriers    = &barrier,
	}
	vk.CmdPipelineBarrier2(cmd, &dep)
	if !vulkan_end_command_buffer(cmd) || !vulkan_submit_graphics_and_wait(cmd) {
		vulkan_fill_shutdown()
		return false
	}
	state.initialized = true
	return true
}

vulkan_fill_shutdown :: proc() {
	state := &VULKAN_FILL_STATE
	vulkan_destroy_buffer_now(&state.zero)
	vulkan_destroy_buffer_now(&state.ones)
	state.initialized = false
}

// vulkan_cmd_fill_buffer writes `value` to `[offset, offset + size)` using the
// transfer stage. Supports the two patterns the engine uses.
vulkan_cmd_fill_buffer :: proc(
	cmd: vk.CommandBuffer,
	buffer: vk.Buffer,
	offset: vk.DeviceSize,
	size: vk.DeviceSize,
	value: u32,
) {
	if cmd == {} || buffer == {} || size == 0 do return
	if value != 0 && value != 0xFFFFFFFF {
		log.errorf("[BF_GPU/Vulkan] vk fill unsupported pattern 0x%08X", value)
		return
	}
	state := &VULKAN_FILL_STATE
	src := state.zero
	if value == 0xFFFFFFFF do src = state.ones
	if !state.initialized || src.buffer == {} {
		log.error("[BF_GPU/Vulkan] buffer fill requested before fill sources were initialised")
		return
	}
	remaining := size
	dst_offset := offset
	for remaining > 0 {
		chunk := min(remaining, FILL_SOURCE_BYTES)
		region := vk.BufferCopy {
			srcOffset = 0,
			dstOffset = dst_offset,
			size      = chunk,
		}
		vk.CmdCopyBuffer(cmd, src.buffer, buffer, 1, &region)
		dst_offset += chunk
		remaining -= chunk
	}
}
