// BF_GPU/Asset_Gather.odin
//
// Asset decode / read-ahead gather stage.
//
// The upload step (asset_loader_step) used to read and pack every cooked asset
// inline, so a large map stalled the frame on file I/O and index rebasing before
// it could touch the GPU. This stage runs earlier in the frame (Render_Extract)
// and, on the worker pool, does the CPU-heavy read work for every asset type:
//
//   * Models are fully decoded and packed into CPU-only Decoded_Model payloads
//     (the packing itself, including index rebasing and vertex stamping).
//   * Every other file-backed, streamed type (textures, materials) is read into
//     a per-partition prefetch buffer. The upload step's read_asset_file consumes
//     those bytes, so the upload thread never blocks on the disk.
//
// The later upload stage drains the decoded lists and commits them (arena alloc
// + batched copy + GPU registration), and takes the prefetched bytes for the
// texture / material passes, so all DB / GPU mutation stays serial.
//
// GATHER_PARTITIONS copies of the system are registered with disjoint write
// masks, so the DAG runs them concurrently on separate workers instead of one
// system fanning out with parallel_for. A source is assigned to a partition by a
// hash of its source path, so two systems never touch the same file. Each
// partition owns its own decoded list and prefetch buffer. The stage barrier
// orders gather before upload, which is the only synchronization the hand-off
// needs.

package BF_GPU

import "core:os"
import "core:strings"
import "core:sync"
import Core "../../Core"

// Gather systems (and their buffers) run in parallel. Four matches the worker
// count of a typical desktop and keeps the write masks distinct.
GATHER_PARTITIONS :: 4

// Decoded models each partition may hold before the upload stage drains them.
// Kept in step with LOADER_MODEL_STEP_CAP so decode never outruns commit and the
// backlog (and its memory) stays bounded.
GATHER_MAX_FILES :: (LOADER_MODEL_STEP_CAP + GATHER_PARTITIONS - 1) / GATHER_PARTITIONS

// File read-ahead limits per partition. A partition reads at most
// GATHER_PREFETCH_FILES new files per frame and buffers at most
// GATHER_PREFETCH_PENDING entries / GATHER_PREFETCH_BYTES bytes, so the prefetch
// pool cannot grow to gigabytes while the upload budget trickles it out.
GATHER_PREFETCH_FILES   :: 8
GATHER_PREFETCH_PENDING :: 16
GATHER_PREFETCH_BYTES   :: 16 * 1024 * 1024

// source_partition maps a source to exactly one partition, so the gather
// systems never race to read the same file.
@(private)
source_partition :: proc(source: string) -> int {
	h := u32(2166136261) // FNV-1a
	for c in source {
		h = (h ~ u32(c)) * 16777619
	}
	return int(h % GATHER_PARTITIONS)
}

// asset_type_is_prefetchable reports whether a queued record of `type` is read
// from disk by the upload step through read_asset_file. Models are excluded:
// the gather decodes them directly into Decoded_Model instead of raw bytes.
@(private)
asset_type_is_prefetchable :: proc(type: Core.Asset_Type) -> bool {
	return type == .Texture || type == .Material
}

// loader_prefetch_has reports whether `source` is already gathered in its
// partition, so a partition does not re-read it every frame.
@(private)
loader_prefetch_has :: proc(loader: ^Asset_Loader, source: string) -> bool {
	p := source_partition(source)
	sync.mutex_lock(&loader.prefetch_locks[p])
	defer sync.mutex_unlock(&loader.prefetch_locks[p])
	for &entry in loader.prefetch_parts[p] {
		if entry.path == source do return true
	}
	return false
}

// loader_take_prefetched removes and returns the gathered bytes for `source`.
// The returned slice is owned by loader.prefetch_alloc; the caller copies it
// into loader.allocator (or frees it with prefetch_alloc).
loader_take_prefetched :: proc(loader: ^Asset_Loader, source: string) -> (data: []u8, ok: bool) {
	if loader == nil || !loader.prefetch_enabled || len(source) == 0 do return nil, false
	p := source_partition(source)
	sync.mutex_lock(&loader.prefetch_locks[p])
	for &entry, i in loader.prefetch_parts[p] {
		if entry.path != source do continue
		data = entry.data
		entry.data = nil
		if len(entry.path) > 0 do delete(entry.path, loader.allocator)
		unordered_remove(&loader.prefetch_parts[p], i)
		ok = true
		break
	}
	sync.mutex_unlock(&loader.prefetch_locks[p])
	return
}

// gather_models decodes the queued models assigned to `partition` into that
// partition's decoded list. Reads and packing are pure CPU work; no asset-DB or
// GPU state is mutated here, which is what lets four workers run concurrently.
@(private)
gather_models :: proc(
	loader: ^Asset_Loader,
	store: ^GPU_Resource_Store,
	gpu: ^GPU_Scene,
	db: ^Core.Asset_DB,
	partition: int,
) {
	list := &loader.decoded_parts[partition]
	needed := GATHER_MAX_FILES - len(list)
	if needed <= 0 do return

	meshlets_enabled := gpu.settings.mesh_shaders

	// Snapshot the queued model records this partition owns. `items` borrows the
	// record sources; only the small array is allocated.
	Item :: struct {
		id:     Core.Asset_ID,
		source: string,
	}
	items := make([dynamic]Item, 0, needed, loader.allocator)
	defer delete(items)

	for &record in db.records {
		if len(items) >= needed do break
		if record.state != .Queued || record.type != .Model do continue
		if record.id == Core.ASSET_INVALID do continue
		if source_partition(record.source) != partition do continue
		// Already decoded and waiting for the commit stage: do not decode twice.
		already := false
		for &d in list {
			if d.record_id == record.id {
				already = true
				break
			}
		}
		if already do continue
		// Two records can name the same file; dedupe the batch before decoding.
		duplicate := false
		for it in items {
			if it.source == record.source {
				duplicate = true
				break
			}
		}
		if duplicate do continue
		append(&items, Item{record.id, record.source})
	}
	if len(items) == 0 do return

	for it in items {
		// Re-resolve: the DB is stable during Render_Extract (all mutation happens
		// on the upload stage, after the stage barrier).
		rec := Core.asset_get(db, it.id)
		if rec == nil || rec.state != .Queued do continue
		decoded := loader_decode_model(loader, store, gpu, rec, meshlets_enabled)
		append(list, decoded)
	}
}

// gather_asset_files reads the queued texture / material files assigned to
// `partition` into its prefetch buffer. The upload step's read_asset_file takes
// them by source, so the upload thread never touches the disk for these types.
@(private)
gather_asset_files :: proc(loader: ^Asset_Loader, db: ^Core.Asset_DB, partition: int) {
	if !loader.prefetch_enabled do return

	pending_count := 0
	pending_bytes := 0
	sync.mutex_lock(&loader.prefetch_locks[partition])
	for &entry in loader.prefetch_parts[partition] {
		pending_count += 1
		pending_bytes += len(entry.data)
	}
	sync.mutex_unlock(&loader.prefetch_locks[partition])
	if pending_count >= GATHER_PREFETCH_PENDING || pending_bytes >= GATHER_PREFETCH_BYTES do return

	read_count := 0
	for &record in db.records {
		if read_count >= GATHER_PREFETCH_FILES do break
		if record.state != .Queued || record.id == Core.ASSET_INVALID do continue
		if !asset_type_is_prefetchable(record.type) do continue
		if source_partition(record.source) != partition do continue
		if loader_prefetch_has(loader, record.source) do continue

		resolved, ok := asset_root_path(loader, record.source)
		if !ok do continue
		data, err := os.read_entire_file(resolved, loader.prefetch_alloc)
		delete(resolved, loader.allocator)
		if err != nil do continue

		sync.mutex_lock(&loader.prefetch_locks[partition])
		append(&loader.prefetch_parts[partition], Prefetch_Entry {
			path = strings.clone(record.source, loader.allocator),
			data = data,
		})
		sync.mutex_unlock(&loader.prefetch_locks[partition])

		read_count += 1
		pending_bytes += len(data)
		if pending_bytes >= GATHER_PREFETCH_BYTES do break
	}
}

// loader_clear_prefetch drops every buffered read-ahead entry. A re-cook or a
// DB reset can rewrite the files the buffers hold, so the bytes are stale.
@(private)
loader_clear_prefetch :: proc(loader: ^Asset_Loader) {
	for p in 0 ..< GATHER_PARTITIONS {
		sync.mutex_lock(&loader.prefetch_locks[p])
		for &entry in loader.prefetch_parts[p] {
			if len(entry.path) > 0 do delete(entry.path, loader.allocator)
			if entry.data != nil do delete(entry.data, loader.prefetch_alloc)
		}
		clear(&loader.prefetch_parts[p])
		sync.mutex_unlock(&loader.prefetch_locks[p])
	}
}

// asset_gather_step runs the read/decode work for `partition`: model decode
// first, then texture / material read-ahead. Reads and packing are pure CPU
// work; no asset-DB or GPU state is mutated here.
asset_gather_step :: proc(partition: int) {
	s := &MODULE_STATE_VALUE
	if !s.initialized do return
	loader := &s.asset_loader
	if !loader.initialized do return
	db := loader.db
	if !Core.asset_db_is_valid(db) do return
	store := &s.store
	if !gpu_store_is_valid(store) do return

	gather_models(loader, store, &s.gpu, db, partition)
	gather_asset_files(loader, db, partition)
}

// One entry point per partition: the DAG needs a distinct execute proc per
// system, and the distinct write masks let the copies run concurrently.
asset_gather_step_0 :: proc(raw_ctx: rawptr) { _ = raw_ctx; asset_gather_step(0) }
asset_gather_step_1 :: proc(raw_ctx: rawptr) { _ = raw_ctx; asset_gather_step(1) }
asset_gather_step_2 :: proc(raw_ctx: rawptr) { _ = raw_ctx; asset_gather_step(2) }
asset_gather_step_3 :: proc(raw_ctx: rawptr) { _ = raw_ctx; asset_gather_step(3) }
