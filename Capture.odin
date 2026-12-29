// Engine/src/Modules/BF_GPU/Capture.odin
//
// One-shot swapchain capture for headless verification / CI. When
// BF_GPU_CAPTURE is set, present is skipped, frame CAPTURE_FRAME copies the
// rendered swapchain image to `bf_gpu_capture.png`, and the process exits.
// BF_GPU_CAPTURE_FRAME=<n> overrides the settle heuristic.

package BF_GPU

import "core:c"
import "core:fmt"
import "core:os"
import "core:strconv"
import vk "vendor:vulkan"
import vma "../../dependencies/odin-vma"
import stbi "vendor:stb/image"

CAPTURE_FRAME :: 40
CAPTURE_PATH  :: "bf_gpu_capture.png"

// Earliest frame the capture can fire on; keeps empty scenes deterministic.
CAPTURE_MIN_FRAME :: 10

// The application's camera hook runs a few frames after the assets settle, so
// the capture waits for this many consecutive settled frames.
CAPTURE_SETTLE_FRAMES :: 5

// Hard deadline: a deliberately streamed scene never reaches the settle
// condition.
CAPTURE_MAX_FRAME :: 300

@(private)
CAPTURE_BUFFER: vk.Buffer
@(private)
CAPTURE_ALLOC: vma.Allocation
@(private)
CAPTURE_STAGING: bool
@(private)
CAPTURE_DONE: bool
@(private)
CAPTURE_MODE: bool
@(private)
CAPTURE_MODE_INIT: bool
@(private)
CAPTURE_SETTLED_FRAMES: u32
@(private)
CAPTURE_FORCED_FRAME: int = -1

// capture_forced_frame reads BF_GPU_CAPTURE_FRAME once; a positive value
// overrides the settle heuristic and captures on that renderer frame.
@(private)
capture_forced_frame :: proc() -> int {
	if CAPTURE_FORCED_FRAME < 0 {
		CAPTURE_FORCED_FRAME = 0
		if v, ok := os.lookup_env_alloc("BF_GPU_CAPTURE_FRAME", context.temp_allocator); ok {
			if n, parsed := strconv.parse_int(v); parsed && n > 0 do CAPTURE_FORCED_FRAME = n
		}
	}
	return CAPTURE_FORCED_FRAME
}

// capture_enabled is true when BF_GPU_CAPTURE is set in the environment.
capture_enabled :: proc() -> bool {
	if !CAPTURE_MODE_INIT {
		CAPTURE_MODE_INIT = true
		value := os.get_env_alloc("BF_GPU_CAPTURE", context.allocator)
		CAPTURE_MODE = len(value) > 0
		fmt.printfln("[BF_GPU] capture mode = %v (env len=%d)", CAPTURE_MODE, len(value))
	}
	return CAPTURE_MODE
}

// capture_should_fire reports whether the capture fires this frame. Every
// asset must have delivered its first GPU payload and no upload may be
// pending, and the scene must stay settled for CAPTURE_SETTLE_FRAMES
// consecutive frames (the camera setup runs after the scene has models).
capture_should_fire :: proc() -> bool {
	if !capture_enabled() do return false
	frame := BF_GPU_STATE.module.frame_ctx.frame_idx
	if forced := capture_forced_frame(); forced > 0 {
		return u64(frame) >= u64(forced)
	}
	if frame < CAPTURE_MIN_FRAME do return false

	settled := asset_loader_has_pending(&BF_GPU_STATE.module.asset_loader) == false &&
	           len(BF_GPU_STATE.module.gpu.pending_asset_uploads) == 0
	// Wait for a frame that actually ran the visibility chain; a
	// bootstrap-skipped frame records only the clear/sky image.
	// `frame_model_count == 0` keeps empty scenes capturable.
	rendered := BF_GPU_STATE.module.gpu.frame_model_count == 0 ||
	            BF_GPU_STATE.module.gpu.frame_culling.model_candidates > 0
	if !settled || !rendered {
		CAPTURE_SETTLED_FRAMES = 0
		return frame >= CAPTURE_MAX_FRAME
	}
	CAPTURE_SETTLED_FRAMES += 1
	return CAPTURE_SETTLED_FRAMES >= CAPTURE_SETTLE_FRAMES || frame >= CAPTURE_MAX_FRAME
}

@(private)
capture_width :: proc() -> int {
	return int(BF_GPU_STATE.vulkan.swapchain.extent.width)
}

@(private)
capture_height :: proc() -> int {
	return int(BF_GPU_STATE.vulkan.swapchain.extent.height)
}

@(private)
capture_ensure_buffer :: proc() -> bool {
	w := capture_width()
	h := capture_height()
	if w == 0 || h == 0 do return false
	if CAPTURE_STAGING do return true

	create_info := vk.BufferCreateInfo {
		sType       = .BUFFER_CREATE_INFO,
		size        = vk.DeviceSize(w * h * 4),
		usage       = {.TRANSFER_DST},
		sharingMode = .EXCLUSIVE,
	}
	alloc_info := vma.AllocationCreateInfo {
		usage         = .CPU_ONLY,
		requiredFlags = {.HOST_VISIBLE, .HOST_COHERENT},
	}
	if vma.CreateBuffer(
		BF_GPU_STATE.vulkan.allocator,
		create_info,
		alloc_info,
		&CAPTURE_BUFFER,
		&CAPTURE_ALLOC,
		nil,
	) != .SUCCESS {
		fmt.eprintln("[BF_GPU] capture: buffer creation failed")
		return false
	}
	CAPTURE_STAGING = true
	return true
}

// capture_shutdown releases the one-shot readback buffer during renderer
// teardown so the capture path leaves no leaked VkBuffer behind.
capture_shutdown :: proc() {
	if CAPTURE_BUFFER != {} && CAPTURE_ALLOC != nil && BF_GPU_STATE.vulkan.allocator != nil {
		vma.DestroyBuffer(BF_GPU_STATE.vulkan.allocator, CAPTURE_BUFFER, CAPTURE_ALLOC)
	}
	CAPTURE_BUFFER = {}
	CAPTURE_ALLOC = nil
	CAPTURE_STAGING = false
}

// capture_record inserts the transition + copy into the frame's command
// buffer. Call after the shading pass leaves the image in PRESENT_SRC_KHR and
// before vkEndCommandBuffer.
capture_record :: proc(cmd: vk.CommandBuffer, image_index: u32) -> bool {
	if !capture_ensure_buffer() do return false
	image := BF_GPU_STATE.vulkan.swapchain.images[image_index]
	if image == {} do return false

	vulkan_image_barrier(
		cmd,
		image,
		{.COLOR_ATTACHMENT_OUTPUT},
		{},
		{.COPY},
		{.TRANSFER_READ},
		.PRESENT_SRC_KHR,
		.TRANSFER_SRC_OPTIMAL,
	)

	region := vk.BufferImageCopy {
		imageSubresource = {
			aspectMask     = {.COLOR},
			mipLevel       = 0,
			baseArrayLayer = 0,
			layerCount     = 1,
		},
		imageExtent = {u32(capture_width()), u32(capture_height()), 1},
	}
	vk.CmdCopyImageToBuffer(cmd, image, .TRANSFER_SRC_OPTIMAL, CAPTURE_BUFFER, 1, &region)

	// Restore PRESENT_SRC so the regular present path stays legal.
	vulkan_image_barrier(
		cmd,
		image,
		{.COPY},
		{.TRANSFER_READ},
		{.BOTTOM_OF_PIPE},
		{},
		.TRANSFER_SRC_OPTIMAL,
		.PRESENT_SRC_KHR,
	)
	BF_GPU_STATE.vulkan.swapchain.image_layouts[image_index] = .PRESENT_SRC_KHR
	return true
}

// capture_finish waits for the submission, maps the buffer, writes a PNG and
// terminates the process.
capture_finish :: proc(completion_value: u64) {
	if CAPTURE_DONE do return
	CAPTURE_DONE = true

	if completion_value > 0 {
		if !vulkan_wait_graphics_timeline(completion_value) {
			fmt.eprintln("[BF_GPU] capture: GPU wait failed")
			os.exit(1)
		}
	}

	mapped: rawptr
	if vma.MapMemory(BF_GPU_STATE.vulkan.allocator, CAPTURE_ALLOC, &mapped) != .SUCCESS || mapped == nil {
		fmt.eprintln("[BF_GPU] capture: map failed")
		os.exit(1)
	}

	w := capture_width()
	h := capture_height()
	src := cast([^]u8)mapped
	rgba := make([]u8, w * h * 4)

	// Swapchain formats in practice are B8G8R8A8_* or R8G8B8A8_*.
	bgra := true
	#partial switch BF_GPU_STATE.vulkan.swapchain.format {
	case .R8G8B8A8_UNORM, .R8G8B8A8_SRGB, .R8G8B8A8_SNORM:
		bgra = false
	}

	for i in 0 ..< w * h {
		b := src[i * 4 + 0]
		g := src[i * 4 + 1]
		r := src[i * 4 + 2]
		a := src[i * 4 + 3]
		if !bgra {
			r, b = b, r
		}
		rgba[i * 4 + 0] = r
		rgba[i * 4 + 1] = g
		rgba[i * 4 + 2] = b
		rgba[i * 4 + 3] = a
	}

	written := stbi.write_png(CAPTURE_PATH, c.int(w), c.int(h), 4, raw_data(rgba), c.ptrdiff_t(w * 4))
	vma.UnmapMemory(BF_GPU_STATE.vulkan.allocator, CAPTURE_ALLOC)
	delete(rgba)
	if written == 0 {
		fmt.eprintln("[BF_GPU] capture: stbi_write_png failed")
		os.exit(1)
	}
	// Snapshot diagnostics at the capture frame so the acceptance state matches
	// the image, not the frame-1 file from the periodic dump.
	diag_baseline_update()
	diag_dump_to_file()

	fmt.printfln("[BF_GPU] capture written: %s (%dx%d)", CAPTURE_PATH, w, h)
	// Capture exits directly, so flush the normal teardown path to persist the
	// pipeline cache instead of leaving a cold cache for the next run.
	renderer_shutdown()
	os.exit(0)
}
