// BF_GPU/Asset_Gather.odin
// Asset decode / read-ahead gather stage, running on GATHER_PARTITIONS systems
// with disjoint write masks before the upload stage. Models decode into CPU-only
// Decoded_Model payloads; textures/materials are read into per-partition prefetch
// buffers consumed by the upload step. No DB or GPU mutation happens here; the
// stage barrier orders gather before upload.

package BF_GPU

import "core:os"
import "core:strings"
import "core:sync"
import Core "../../Core"

// Four matches a typical desktop worker count and keeps write masks distinct.
GATHER_PARTITIONS :: 4

// Per-partition decode cap; matches LOADER_MODEL_STEP_CAP so decode never
// outruns commit.
GATHER_MAX_FILES :: (LOADER_MODEL_STEP_CAP + GATHER_PARTITIONS - 1) / GATHER_PARTITIONS

// Per-partition read-ahead limits so the prefetch pool stays bounded while the
// upload budget drains it.
GATHER_PREFETCH_FILES   :: 8
GATHER_PREFETCH_PENDING :: 16
GATHER_PREFETCH_BYTES   :: 16 * 1024 * 1024

// Maps a source to exactly one partition so gather systems never race on a file.
@(private)
source_partition :: proc(source: string) -> int {
	h := u32(2166136261) // FNV-1a
	for c in source {
		h = (h ~ u32(c)) * 16777619
	}
	return int(h % GATHER_PARTITIONS)
}

// Models are excluded: the gather decodes them directly into Decoded_Model.
@(private)
asset_type_is_prefetchable :: proc(type: Core.Asset_Type) -> bool {
	return type == .Texture || type == .Material
}

// Whether `source` is already gathered in its partition.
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

// Returned bytes are owned by loader.prefetch_alloc; the caller copies them into
// loader.allocator or frees them with prefetch_alloc.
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

// Decodes queued models for `partition` into its decoded list (pure CPU work).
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

	// Borrows record sources; only the small array is allocated.
	Item :: struct {
		id:     Core.Asset_ID,
		source: string,
	}
	items := make([dynamic]Item, 0, needed, loader.allocator)
	defer delete(items)

	for id in db.queued {
		if len(items) >= needed do break
		record := Core.asset_get(db, id)
		if record == nil || record.state != .Queued || record.type != .Model do continue
		if source_partition(record.source) != partition do continue
		// Already decoded in this partition's list.
		already := false
		for &d in list {
			if d.record_id == record.id {
				already = true
				break
			}
		}
		if already do continue
		// Two records can name the same file.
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
		// The DB is stable during Render_Extract (mutation happens after the barrier).
		rec := Core.asset_get(db, it.id)
		if rec == nil || rec.state != .Queued do continue
		decoded := loader_decode_model(loader, store, gpu, rec, meshlets_enabled)
		append(list, decoded)
	}
}

// Prefetches queued texture/material files for `partition` so the upload thread
// never touches the disk for them.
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
	for id in db.queued {
		if read_count >= GATHER_PREFETCH_FILES do break
		record := Core.asset_get(db, id)
		if record == nil || record.state != .Queued do continue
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

// Drops all buffered read-ahead entries; a re-cook or DB reset can rewrite them.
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

// Runs model decode then texture/material read-ahead for `partition`.
asset_gather_step :: proc(partition: int) {
	s := &BF_GPU_STATE.module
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

// One proc per partition: the DAG needs a distinct execute proc per system.
asset_gather_step_0 :: proc(raw_ctx: rawptr) { _ = raw_ctx; asset_gather_step(0) }
asset_gather_step_1 :: proc(raw_ctx: rawptr) { _ = raw_ctx; asset_gather_step(1) }
asset_gather_step_2 :: proc(raw_ctx: rawptr) { _ = raw_ctx; asset_gather_step(2) }
asset_gather_step_3 :: proc(raw_ctx: rawptr) { _ = raw_ctx; asset_gather_step(3) }
