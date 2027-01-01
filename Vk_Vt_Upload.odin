// BF_GPU/Vk_Vt_Upload.odin
//
// Device-side virtual-texture tile upload: bind one sparse page to its backing
// memory and copy the tile bytes into it with a one-shot staging blit. The
// residency planner (Vt_Streamer) produces the tile + memory offset; this is the
// executor that performs the bind + copy. The gated self-test re-streams real
// mip-0 tiles through this path so the bind/copy/barrier sequence is exercised
// against the driver before the feedback loop drives it.

package BF_GPU

import "core:fmt"
import vk "vendor:vulkan"
import formats "../../Shared/Asset_Formats"

// Vt_Bind_Group is one image's page binds inside a single vkQueueBindSparse.
Vt_Bind_Group :: struct {
	image: vk.Image,
	binds: []vk.SparseImageMemoryBind,
}

// vulkan_sparse_bind_tiles submits one vkQueueBindSparse covering every group and
// signals `signal_sem` at `signal_value` (a timeline semaphore) instead of
// waiting on a fence. The queue submission that records the page copies waits on
// that value, so the CPU never blocks on the bind. Batching replaces one bind per
// tile with one per frame.
vulkan_sparse_bind_tiles :: proc(
	groups: []Vt_Bind_Group,
	signal_sem: vk.Semaphore,
	signal_value: u64,
) -> bool {
	if len(groups) == 0 do return true
	if !BF_GPU_STATE.vulkan.sparse_binding_queue_available do return false
	if signal_sem == {} || signal_value == 0 do return false

	infos := make([]vk.SparseImageMemoryBindInfo, len(groups), context.temp_allocator)
	active := 0
	for g in groups {
		if len(g.binds) == 0 do continue
		infos[active] = vk.SparseImageMemoryBindInfo {
			image     = g.image,
			bindCount = u32(len(g.binds)),
			pBinds    = raw_data(g.binds),
		}
		active += 1
	}
	if active == 0 do return true

	signal_semaphores := [1]vk.Semaphore{signal_sem}
	signal_values := [1]u64{signal_value}
	timeline_info := vk.TimelineSemaphoreSubmitInfo {
		sType                     = .TIMELINE_SEMAPHORE_SUBMIT_INFO,
		signalSemaphoreValueCount = 1,
		pSignalSemaphoreValues    = &signal_values[0],
	}
	bind_info := vk.BindSparseInfo {
		sType                = .BIND_SPARSE_INFO,
		pNext                = &timeline_info,
		imageBindCount       = u32(active),
		pImageBinds          = raw_data(infos),
		signalSemaphoreCount = 1,
		pSignalSemaphores    = &signal_semaphores[0],
	}
	if res := vk.QueueBindSparse(BF_GPU_STATE.vulkan.graphics_queue, 1, &bind_info, {}); res != .SUCCESS {
		fmt.eprintfln("[BF_GPU/VT] QueueBindSparse(batch) failed: %v (images=%d)", res, active)
		return false
	}
	return true
}

// vulkan_vt_stream_selftest re-streams the first `sample` mip-0 tiles of a
// vulkan_sparse_upload_tile binds `tile` at `memory_offset` and copies the
// tightly packed `data` into the sparse image. The level starts UNDEFINED on its
// first page (the loader only bound the levels above zero); it is transitioned
// around each copy and left SHADER_READ_ONLY_OPTIMAL, so resident pages survive.
vulkan_sparse_upload_tile :: proc(
	img: ^Vulkan_Image,
	tile: Vt_Tile,
	memory_offset: vk.DeviceSize,
	data: []u8,
) -> bool {
	if img == nil || img.sparse == nil || len(data) == 0 do return false
	sparse := img.sparse
	if !vulkan_sparse_bind_tile(sparse, tile, memory_offset) {
		return false
	}

	level := u32(tile.mip)
	mw := max(sparse.width >> level, 1)
	mh := max(sparse.height >> level, 1)
	x0 := u32(tile.x) * sparse.granularity.width
	y0 := u32(tile.y) * sparse.granularity.height
	if x0 >= mw || y0 >= mh do return false
	ew := min(sparse.granularity.width, mw - x0)
	eh := min(sparse.granularity.height, mh - y0)

	staging, staging_alloc, ok := vulkan_create_asset_staging_buffer(raw_data(data), u64(len(data)))
	if !ok do return false
	defer vulkan_destroy_staging_buffer(staging, staging_alloc)

	pool := vulkan_asset_upload_pool()
	if pool == {} do return false
	cmd: vk.CommandBuffer
	alloc_info := vk.CommandBufferAllocateInfo {
		sType              = .COMMAND_BUFFER_ALLOCATE_INFO,
		commandPool        = pool,
		level              = .PRIMARY,
		commandBufferCount = 1,
	}
	if vk.AllocateCommandBuffers(BF_GPU_STATE.vulkan.device, &alloc_info, &cmd) != .SUCCESS do return false
	defer vk.FreeCommandBuffers(BF_GPU_STATE.vulkan.device, pool, 1, &cmd)
	if !vulkan_begin_command_buffer(cmd) do return false

	// A streamed mip-0 page lands in a level the loader never transitioned (it
	// bound only the levels above zero), so the first page transitions from
	// UNDEFINED; later pages go SHADER_READ -> TRANSFER_DST -> SHADER_READ like the
	// bind-all upload, keeping the level matching the bindless descriptor layout.
	first := !sparse.mip_layout_init[level]
	if first do sparse.mip_layout_init[level] = true
	vulkan_image_barrier(
		cmd, sparse.image,
		first ? vk.PipelineStageFlags2{.TOP_OF_PIPE} : vk.PipelineStageFlags2{.ALL_COMMANDS},
		{},
		{.COPY}, {.TRANSFER_WRITE},
		first ? vk.ImageLayout.UNDEFINED : vk.ImageLayout.SHADER_READ_ONLY_OPTIMAL, .TRANSFER_DST_OPTIMAL,
		sparse.aspect, level, 1,
	)
	region := vk.BufferImageCopy {
		bufferOffset     = 0,
		bufferRowLength  = 0,
		bufferImageHeight = 0,
		imageSubresource = {aspectMask = sparse.aspect, mipLevel = level, baseArrayLayer = 0, layerCount = 1},
		imageOffset      = {i32(x0), i32(y0), 0},
		imageExtent      = {ew, eh, 1},
	}
	vk.CmdCopyBufferToImage(cmd, staging, sparse.image, .TRANSFER_DST_OPTIMAL, 1, &region)
	vulkan_image_barrier(
		cmd, sparse.image,
		{.COPY}, {.TRANSFER_WRITE}, {.ALL_COMMANDS}, {.SHADER_READ},
		.TRANSFER_DST_OPTIMAL, .SHADER_READ_ONLY_OPTIMAL,
		sparse.aspect, level, 1,
	)

	if !vulkan_end_command_buffer(cmd) do return false
	return vulkan_submit_graphics_and_wait(cmd)
}

// vulkan_vt_stream_selftest re-streams the first `sample` mip-0 tiles of a
// freshly uploaded VT through vulkan_sparse_upload_tile using their real bytes
// and the offsets bind_all assigned (tile index * tile bytes). Identical output
// proves the bind + copy + barrier path and the page offsets are correct.
vulkan_vt_stream_selftest :: proc(
	handle: Gpu_Image_Handle,
	view: ^formats.Btex_View,
	sample: u32,
) -> (done: u32, ok: bool) {
	img, found := VULKAN_IMAGE_MAP[handle]
	if !found || img == nil || img.sparse == nil do return 0, false
	sparse := img.sparse
	gran_w := sparse.granularity.width
	gran_h := sparse.granularity.height
	tile_bytes := vulkan_sparse_tile_bytes(sparse)
	tx, ty := vt_tile_grid(sparse.width, sparse.height, gran_w, gran_h)
	total := tx * ty
	count := min(sample, total)

	ran := true
	for k in 0 ..< count {
		tile := Vt_Tile {mip = 0, x = u16(k % tx), y = u16(k / tx)}
		size := vt_tile_storage_size(view.mips[0], view.header.format, tile, gran_w, gran_h)
		if size == 0 do continue
		buf := make([]u8, size, context.temp_allocator)
		if vt_tile_copy_out(view, tile, gran_w, gran_h, buf) == 0 do continue
		offset := tile_bytes * vk.DeviceSize(k)
		if !vulkan_sparse_upload_tile(img, tile, offset, buf) {
			ran = false
		}
		done += 1
	}
	return done, ran
}
