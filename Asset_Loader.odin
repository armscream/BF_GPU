// BF_GPU/Asset_Loader.odin
//
// Runtime asset loader. Walks the Core asset database's queued records,
// decodes the cooked files (.btex / .bmat / .bmodel + referenced .bmesh) and
// builds the GPU tables the culling / shading pipelines consume. Model geometry
// is packed into arena-backed vertex / index / descriptor payloads whose device
// addresses Gpu_Model_Addresses points at, so the VkBuffer count stays constant
// as models stream in. Loading is budgeted per step (bytes + ms), dependencies
// first (textures -> materials -> models). A failed asset is not retried until
// its Core record generation changes.

package BF_GPU

import "base:runtime"
import "core:fmt"
import "core:log"
import "core:math"
import "core:mem"
import "core:os"
import "core:path/filepath"
import "core:strings"
import "core:sync"
import "core:time"
import "../../Core"
import mth "../../Core/BF_Math"
import formats "../../Shared/Asset_Formats"

// Streaming budget per submit step (fallback only; project settings override).
// Texture uploads are blocking staging copies, so a tiny budget admits one
// texture per frame and stretches a stalled map load into minutes.
DEFAULT_ASSET_BUDGET_BYTES :: u64(32 * 1024 * 1024)
DEFAULT_ASSET_BUDGET_MS    :: f64(4.0)

// Models finished per loader step. A large map can queue much of its geometry
// in one frame, so cap the count to keep the upload ring and arenas bounded.
LOADER_MODEL_STEP_CAP :: 64

// Frames an unreferenced model is kept before its GPU geometry is evicted. An
// asset still referenced by any visible instance is never a candidate; the
// grace window covers brief visibility gaps while streaming (frustum boundary,
// occlusion) that would otherwise thrash reloads every few seconds.
MODEL_UNREFERENCED_GRACE_FRAMES :: u64(600)
// Models evicted per loader step; eviction frees buffers and touches tables.
MODEL_EVICT_PER_STEP :: 8
// Frames to hold an evicted payload before destroying it (covers in-flight
// frames that still hold the old device addresses).
MODEL_PAYLOAD_DESTROY_DELAY :: u64(4)

// Materials/textures outlive their models by a longer grace window, then are
// evicted once no registered model (materials) or material (textures) uses them.
MATERIAL_RESIDENCY_GRACE_FRAMES :: u64(600)
MATERIAL_EVICT_PER_STEP :: 4
TEXTURE_RESIDENCY_GRACE_FRAMES :: u64(720)
TEXTURE_EVICT_PER_STEP :: 8
// Reduced-mip textures re-upload their full chain a few at a time; upgrades
// bypass the byte budget, so cap them per step.
TEXTURE_UPGRADE_PER_STEP :: 4
// VRAM kept free for render targets, Hi-Z, shadow maps, swapchain and geometry
// arenas. Reduced-mip texture admission kicks in when device-local headroom
// drops below this.
TEXTURE_VRAM_RESERVE :: u64(1024 * 1024 * 1024)
// A single texture may claim at most 1/TEXTURE_VRAM_SHARE of the headroom above
// the reserve, so a burst admits many reduced textures instead of one giant one.
TEXTURE_VRAM_SHARE :: u64(8)
// Tightest per-texture mip budget: enough for the smallest cooked chain. While
// the budget sits here, full-chain upgrades are deferred.
TEXTURE_MIP_MIN_BUDGET :: u64(64 * 1024)
// Usage scans walk every registered material / mesh; amortise them.
RESIDENCY_SCAN_INTERVAL :: u64(15)

// Retiring_Model_Payload is an evicted model's geometry awaiting destruction.
// A streamed model's device-address buffers can be read by both the graphics
// draw and the async compute (culling) dispatch, so the release is gated on the
// graphics *and* compute timeline having passed the submissions that could still
// reference it. `ready_frame` is the fallback when the backend exposes no
// timeline snapshot.
Retiring_Model_Payload :: struct {
	handle:      Gpu_Buffer_Handle,
	gfx_tag:     u64,
	compute_tag: u64,
	ready_frame: u64,
}

// Prefetch_Entry is one file the gather stage read ahead of the upload step.
// `path` is a loader-owned clone; `data` is owned by the prefetch allocator.
Prefetch_Entry :: struct {
	path: string,
	data: []u8,
}

// One Gpu_Mesh_Allocation per supported LOD per (model, mesh).
ASSET_LOD_SLOTS :: 4

// Conservative per-command instance capacity (a floor, not a cap: the loader
// raises it to the scene's actual use, rounded up to a power of two).
ASSET_INSTANCE_CAPACITY :: 32

// Hard ceiling for a single command's instance range; larger scenes split
// across chunks.
ASSET_INSTANCE_CAPACITY_MAX :: 65536

Asset_Loader :: struct {
	db:               ^Core.Asset_DB,
	allocator:        runtime.Allocator,
	root:             string, // borrowed from Project_Settings.asset_root_absolute
	budget_bytes:     u64,
	budget_ms:        f64,
	// failed_generation records, per asset, the record generation seen when the
	// asset failed. The DATABASE generation is deliberately not used: it moves
	// whenever ANY record changes, which would retry every failed asset forever.
	failed_generation: map[Core.Asset_ID]u32,
	node_buffer:      Gpu_Buffer_Handle,
	node_address:     u64, // identity Gpu_Node_Transform slab
	node_ready:       bool,
	// arena_stats_reported records that the one-shot arena usage summary was
	// written after the first streaming batch settled.
	arena_stats_reported: bool,
	// texture_atlas_enabled selects the texture2DArray packing path; disabled by
	// BF_GPU_TEXTURE_ATLAS=0 falls back to one VkImage per texture.
	texture_atlas_enabled: bool,
	// bmesh_cache shares one decoded .bmesh allocation across every .bmodel
	// that references it. Without it a map whose models all point at one large
	// .bmesh re-reads and retains a full copy per model (Bistro: thousands of
	// models * 267 MB), which exhausts memory during streaming.
	bmesh_cache:       map[string][]u8,
	// bmesh_views caches the parsed metadata of a shared .bmesh. Parsing per
	// model re-copied every submesh's metadata (Bistro: 3389 models * ~1.3 MB),
	// which made streaming O(models x submeshes).
	bmesh_views:       map[string]formats.Bmesh_View,
	// bmodel_cache shares one merged .bmodel file's bytes across every cell
	// ("<source>#<index>") that references it. A merged file stores one model per
	// spatial cell; without this cache each cell re-reads the whole file (Bistro:
	// 281 MB), so streaming N cells cost N x file size instead of O(file).
	bmodel_cache:      map[string][]u8,
	// bmodel_views caches the parsed metadata of a shared merged .bmodel. Parsing
	// per cell re-copied every cell's mesh table, which is the same O(cells x
	// metadata) trap the .bmesh view cache exists to avoid.
	bmodel_views:      map[string]formats.Bmodel_View,
	// bmesh_lock serializes the shared .bmodel / .bmesh read and parse caches.
	// The gather workers decode models in parallel, and several cells of one
	// merged file may hit the cache at once; the first miss pays the read while
	// the rest wait, then hit the cache. Holding it across the read is deliberate:
	// it keeps one large merged file from being read four times concurrently.
	bmesh_lock:        sync.Mutex,
	// decoded_parts holds models the gather stage has decoded and packed but not
	// yet committed to the GPU. Each partition owns its own list (only the owning
	// gather system writes it); the upload stage drains every list after the stage
	// barrier. This is the hand-off that moves the expensive per-model packing off
	// the upload step and onto the worker pool.
	decoded_parts:     [GATHER_PARTITIONS][dynamic]Decoded_Model,
	// Prefetch gather: earlier DAG stages (BF_GPU.Asset_Gather.*) read queued
	// asset files into per-partition buffers in parallel so the upload step never
	// blocks on file I/O. The stage barrier orders gather before upload; entries
	// are taken (and copied into loader.allocator) by read_asset_file /
	// loader_read_bmesh.
	prefetch_parts:   [GATHER_PARTITIONS][dynamic]Prefetch_Entry,
	prefetch_locks:   [GATHER_PARTITIONS]sync.Mutex,
	prefetch_alloc:   runtime.Allocator,
	prefetch_enabled: bool,
	// pending_cache memoizes asset_loader_has_pending against the asset DB
	// generation, so an idle loader stops rescanning every record each frame.
	// The DB generation moves on every request / state change, which is exactly
	// when the cached answer may become stale.
	pending_cache_valid:      bool,
	pending_cache:            bool,
	pending_cache_generation: u64,
	// Model residency: the frame each model asset was last referenced by a
	// visible instance, and a retirement queue for arena payloads whose model
	// was evicted. Buffers are freed a few frames late so an in-flight culling
	// dispatch that still holds the old addresses cannot read freed geometry.
	model_last_used:   map[Core.Asset_ID]u64,
	// model_live_count is refreshed each residency step from the live instances.
	// A model referenced by any chunk is never evicted; an unreferenced one uses
	// MODEL_UNREFERENCED_GRACE_FRAMES instead of the long shared-asset window.
	model_live_count:  map[Core.Asset_ID]u32,
	residency_frame:   u64,
	retiring_payloads: [dynamic]Retiring_Model_Payload,
	material_last_used: map[Core.Asset_ID]u64,
	texture_last_used:  map[GPU_Texture_ID]u64,
	// texture_upgrades marks textures uploaded with dropped top mips; they are
	// re-read and replaced with the full chain on a later step.
	texture_upgrades:   map[Core.Asset_ID]bool,
	// texture_mip_budget is this step's per-texture chain byte cap derived from
	// the device-local VRAM headroom. When it is small the loader admits
	// reduced-mip copies (and defers upgrades) so a large map cannot exhaust VRAM
	// in one burst. 0 means "unknown; use the step byte budget only".
	texture_mip_budget: u64,
	// pinned_textures are textures the editor needs to stay resident (terrain
	// material samplers are not referenced by any GPU material, so the residency
	// scan would otherwise evict them immediately).
	pin_lock:         sync.Mutex,
	pinned_textures:  map[Core.Asset_ID]bool,
	// reload_lock / reload_queue stage editor-requested model reloads. The
	// render thread evicts the old GPU payload and requeues the record so the
	// re-cooked .bmodel/.bmesh is read without restarting the editor.
	reload_lock:      sync.Mutex,
	reload_queue:     [dynamic]Core.Asset_ID,
	initialized:      bool,
}

asset_loader_init :: proc(
	loader: ^Asset_Loader,
	db: ^Core.Asset_DB,
	root: string,
	budget_bytes: u64 = 0,
	budget_ms: f64 = 0,
	allocator := context.allocator,
) -> bool {
	if loader == nil do return false
	if loader.initialized do return true
	loader.allocator = allocator
	loader.db = db
	loader.root = root
	loader.budget_bytes = budget_bytes > 0 ? budget_bytes : DEFAULT_ASSET_BUDGET_BYTES
	loader.budget_ms = budget_ms > 0 ? budget_ms : DEFAULT_ASSET_BUDGET_MS
	loader.failed_generation = make(map[Core.Asset_ID]u32, allocator)
	loader.bmesh_cache = make(map[string][]u8, allocator)
	loader.bmesh_views = make(map[string]formats.Bmesh_View, allocator)
	loader.bmodel_cache = make(map[string][]u8, allocator)
	loader.bmodel_views = make(map[string]formats.Bmodel_View, allocator)
	for i in 0 ..< GATHER_PARTITIONS {
		loader.prefetch_parts[i] = make([dynamic]Prefetch_Entry, 0, 64, allocator)
		loader.decoded_parts[i] = make([dynamic]Decoded_Model, 0, 16, allocator)
	}
	loader.prefetch_alloc = runtime.heap_allocator()
	loader.prefetch_enabled = true
	loader.model_last_used = make(map[Core.Asset_ID]u64, allocator)
	loader.model_live_count = make(map[Core.Asset_ID]u32, allocator)
	loader.retiring_payloads = make([dynamic]Retiring_Model_Payload, 0, 32, allocator)
	loader.material_last_used = make(map[Core.Asset_ID]u64, allocator)
	loader.texture_last_used = make(map[GPU_Texture_ID]u64, allocator)
	loader.texture_upgrades = make(map[Core.Asset_ID]bool, allocator)
	loader.pinned_textures = make(map[Core.Asset_ID]bool, allocator)
	loader.reload_queue = make([dynamic]Core.Asset_ID, 0, 8, allocator)
	atlas_env := os.get_env_alloc("BF_GPU_TEXTURE_ATLAS", context.temp_allocator)
	loader.texture_atlas_enabled = !(atlas_env == "0" || atlas_env == "off" || atlas_env == "false")
	loader.initialized = true
	return true
}

// loader_clear_shared_asset_caches frees the shared merged .bmodel / .bmesh
// byte and parse caches. Callers must destroy any decoded-but-uncommitted
// models first: their slots borrow views from these caches.
@(private)
loader_clear_shared_asset_caches :: proc(loader: ^Asset_Loader) {
	sync.mutex_lock(&loader.bmesh_lock)
	defer sync.mutex_unlock(&loader.bmesh_lock)

	for key, data in loader.bmesh_cache {
		delete(data, loader.allocator)
		delete(key, loader.allocator)
	}
	clear(&loader.bmesh_cache)
	for key, data in loader.bmodel_cache {
		delete(data, loader.allocator)
		delete(key, loader.allocator)
	}
	clear(&loader.bmodel_cache)

	for key, view in loader.bmesh_views {
		view := view
		formats.bmesh_view_destroy(&view)
		delete(key, loader.allocator)
	}
	clear(&loader.bmesh_views)
	for key, view in loader.bmodel_views {
		view := view
		formats.bmodel_view_destroy(&view)
		delete(key, loader.allocator)
	}
	clear(&loader.bmodel_views)
}

asset_loader_destroy :: proc(loader: ^Asset_Loader, backend: ^GPU_Backend) {
	if loader == nil || !loader.initialized do return
	if loader.node_buffer != Gpu_Buffer_Handle(0) && backend != nil && backend.destroy_buffer != nil {
		backend.destroy_buffer(loader.node_buffer)
	}
	// Destroy decoded models first: their slots borrow the cached views.
	for p in 0 ..< GATHER_PARTITIONS {
		for &decoded in loader.decoded_parts[p] {
			decoded_model_destroy(loader, &decoded)
		}
		delete(loader.decoded_parts[p])
	}
	loader_clear_shared_asset_caches(loader)
	delete(loader.bmesh_cache)
	delete(loader.bmodel_cache)
	delete(loader.bmesh_views)
	delete(loader.bmodel_views)
	for p in 0 ..< GATHER_PARTITIONS {
		sync.mutex_lock(&loader.prefetch_locks[p])
		for &entry in loader.prefetch_parts[p] {
			if len(entry.path) > 0 do delete(entry.path, loader.allocator)
			if entry.data != nil do delete(entry.data, loader.prefetch_alloc)
		}
		delete(loader.prefetch_parts[p])
		sync.mutex_unlock(&loader.prefetch_locks[p])
	}
	delete(loader.model_last_used)
	delete(loader.model_live_count)
	delete(loader.retiring_payloads)
	delete(loader.material_last_used)
	delete(loader.texture_last_used)
	delete(loader.texture_upgrades)
	delete(loader.pinned_textures)
	delete(loader.failed_generation)
	delete(loader.reload_queue)
	loader^ = {}
}

// asset_loader_reset is called when the project / asset database is replaced;
// it drops the failed-retry memo so every asset is eligible again.
asset_loader_reset :: proc(loader: ^Asset_Loader) {
	if loader == nil do return
	clear(&loader.failed_generation)
	clear(&loader.model_last_used)
	clear(&loader.model_live_count)
	clear(&loader.material_last_used)
	clear(&loader.texture_last_used)
	clear(&loader.texture_upgrades)
	sync.mutex_lock(&loader.pin_lock)
	clear(&loader.pinned_textures)
	sync.mutex_unlock(&loader.pin_lock)
	sync.mutex_lock(&loader.reload_lock)
	clear(&loader.reload_queue)
	sync.mutex_unlock(&loader.reload_lock)
	loader.pending_cache_valid = false
	loader.arena_stats_reported = false
	// A DB replacement invalidates any buffered read-ahead bytes.
	loader_clear_prefetch(loader)
	// Drop any decoded-but-uncommitted models; their slots may borrow a .bmesh
	// view the reset/reload is about to invalidate.
	for p in 0 ..< GATHER_PARTITIONS {
		for &decoded in loader.decoded_parts[p] {
			decoded_model_destroy(loader, &decoded)
		}
		clear(&loader.decoded_parts[p])
	}
	// A project / asset-root swap can repoint every source, so the shared file
	// caches must not survive it.
	loader_clear_shared_asset_caches(loader)
}

// asset_loader_pin_texture marks a texture as editor-owned so the residency
// scan never evicts it. Terrain material samplers have no GPU material that
// references them, so without this they unload before the editor can apply them.
asset_loader_pin_texture :: proc(loader: ^Asset_Loader, asset: Core.Asset_ID) {
	if loader == nil || !loader.initialized || asset == Core.ASSET_INVALID do return
	sync.mutex_lock(&loader.pin_lock)
	loader.pinned_textures[asset] = true
	sync.mutex_unlock(&loader.pin_lock)
}

// asset_loader_request_reload queues an asset for a forced reload on the render
// thread. A model reload evicts its GPU payload and requeues it; a material
// reload re-reads the .bmat container and updates its slots in place.
asset_loader_request_reload :: proc(loader: ^Asset_Loader, asset: Core.Asset_ID) {
	if loader == nil || !loader.initialized || asset == Core.ASSET_INVALID do return
	sync.mutex_lock(&loader.reload_lock)
	defer sync.mutex_unlock(&loader.reload_lock)
	for queued in loader.reload_queue {
		if queued == asset do return
	}
	append(&loader.reload_queue, asset)
}

// asset_loader_drain_reloads applies queued reloads. Call on the render thread
// before residency runs so the evicted model is requested in the same frame.
@(private)
asset_loader_drain_reloads :: proc(
	loader: ^Asset_Loader,
	store: ^GPU_Resource_Store,
	backend: ^GPU_Backend,
	gpu: ^GPU_Scene,
	scene: ^Render_Scene,
) {
	sync.mutex_lock(&loader.reload_lock)
	if len(loader.reload_queue) == 0 {
		sync.mutex_unlock(&loader.reload_lock)
		return
	}
	reloads: [dynamic]Core.Asset_ID
	reloads = make([dynamic]Core.Asset_ID, 0, len(loader.reload_queue), loader.allocator)
	for asset in loader.reload_queue do append(&reloads, asset)
	clear(&loader.reload_queue)
	sync.mutex_unlock(&loader.reload_lock)
	defer delete(reloads)

	had_model_reload := false
	for asset in reloads {
		record := Core.asset_get(loader.db, asset)
		if record != nil && record.type == .Material {
			_ = loader_reload_material(loader, store, gpu, asset)
			continue
		}
		had_model_reload = true
		_ = asset_evict_model(loader, store, backend, gpu, asset)
		// A live instance keeps its old GPU model id until it is touched; clear it
		// so extraction re-resolves onto the freshly loaded model next frame.
		if scene != nil {
			for &instance, slot in scene.instances {
				if .Live not_in instance.flags do continue
				if slot >= len(scene.origins) do continue
				if scene.origins[slot].model.id != asset do continue
				instance.gpu_model = GPU_MODEL_INVALID
				instance.flags |= {.Pending_Asset}
			}
		}
		if record := Core.asset_get(loader.db, asset); record != nil {
			_ = Core.asset_mark_unloaded(loader.db, asset)
			_ = Core.asset_request(loader.db, asset)
		}
	}
	if !had_model_reload do return

	// The re-cooked mesh may share its .bmesh with models that are still
	// resident; drop the decode cache so the next load reads the new bytes.
	// Destroy any decoded-but-uncommitted models first: their slots borrow the
	// .bmesh views this is about to free.
	loader_clear_prefetch(loader)
	for p in 0 ..< GATHER_PARTITIONS {
		for &decoded in loader.decoded_parts[p] {
			decoded_model_destroy(loader, &decoded)
		}
		clear(&loader.decoded_parts[p])
	}
	// Re-cooked bytes and views must be re-read and re-parsed, not reused.
	loader_clear_shared_asset_caches(loader)
}

// -------------------------------
// Step.
// -------------------------------

@(private)
Loader_Result :: enum {
	Ready,
	// Pending means a dependency (texture / material / file budget) is
	// not resolved yet. The record stays queued and is retried next step
	// without being memoized as a failure.
	Pending,
	Failed,
}

@(private)
Loader_Budget :: struct {
	bytes: u64,
	start: time.Tick,
}

// Staged textures are collected for the whole texture pass, then packed into
// resolution-compatible atlases in one upload batch.
@(private)
Texture_Staging :: struct {
	asset:      Core.Asset_ID,
	width:      u32,
	height:     u32,
	mip_count:  u32,
	format:     Image_Format,
	sampler:    Sampler_Description,
	usage:      Image_Usage,
	data:       []u8, // owned copy of the packed mip chain
	file_bytes: u64,
	// upgrading marks a staged texture that already has a reduced-mip copy on
	// the GPU; its full chain uploads regardless of the step budget.
	upgrading:  bool,
	virtual_texture: bool,
}

@(private)
Texture_Batch :: struct {
	items: [dynamic]Texture_Staging,
}

@(private)
budget_exhausted :: proc(b: ^Loader_Budget, limit_bytes: u64, limit_ms: f64) -> bool {
	if b.bytes >= limit_bytes do return true
	if limit_ms > 0 && time.duration_milliseconds(time.tick_since(b.start)) >= limit_ms do return true
	return false
}

// asset_residency_step drives GPU model residency from the visible instance set
// that extraction produced this frame. Visible models are marked used and
// requested when they have no GPU model yet; models unreferenced for the grace
// window are evicted, which frees their arena geometry and instance range and
// returns the asset record to Unloaded so a later request reloads it.
@(private)
asset_residency_step :: proc(
	loader: ^Asset_Loader,
	store: ^GPU_Resource_Store,
	backend: ^GPU_Backend,
	gpu: ^GPU_Scene,
	scene: ^Render_Scene,
) {
	if loader == nil || store == nil || backend == nil || gpu == nil || scene == nil do return
	if !Core.asset_db_is_valid(loader.db) do return
	loader.residency_frame += 1
	frame := loader.residency_frame

	// Apply editor reload requests first: an evicted model is re-requested below
	// (or by the residency pass) and reloads from the re-cooked files.
	asset_loader_drain_reloads(loader, store, backend, gpu, scene)

	// Destroy payloads whose eviction submissions have completed on both the
	// graphics and compute timelines. This is what keeps eviction safe: a frame
	// still in flight on either queue may be reading the old device addresses.
	has_timeline := backend.timeline_snapshot != nil
	completed_gfx, completed_compute: u64
	if has_timeline {
		_, _, completed_gfx, completed_compute = backend.timeline_snapshot()
	}
	write := 0
	for &retiring in loader.retiring_payloads {
		ready: bool
		if has_timeline {
			ready = completed_gfx >= retiring.gfx_tag && completed_compute >= retiring.compute_tag
		} else {
			ready = frame >= retiring.ready_frame
		}
		if ready {
			backend.destroy_buffer(retiring.handle)
			continue
		}
		loader.retiring_payloads[write] = retiring
		write += 1
	}
	resize(&loader.retiring_payloads, write)

	// Mark and request every model referenced by a live visible instance. The
	// per-asset live count makes eviction chunk-scoped: an asset is only a
	// candidate when no chunk references it any more.
	clear(&loader.model_live_count)
	for instance, slot in scene.instances {
		if .Live not_in instance.flags do continue
		if slot >= len(scene.origins) do continue
		origin := &scene.origins[slot]
		asset := origin.model.id
		if asset == Core.ASSET_INVALID do continue
		loader.model_last_used[asset] = frame
		live := loader.model_live_count[asset]
		loader.model_live_count[asset] = live + 1
		if gpu_model_find(store, asset) == GPU_MODEL_INVALID {
			// Request once; a failed asset is not retried until its record
			// changes, and re-requesting it every frame would bump the DB
			// generation and thrash the loader.
			if rec := Core.asset_get(loader.db, asset); rec != nil && rec.state != .Failed {
				_ = Core.asset_request(loader.db, asset)
			}
		}
		// A material override is a separate asset dependency. Once its container
		// resolves, pull only the bound material's textures instead of the whole
		// shared .bmat set.
		if instance.gpu_material_override == GPU_MATERIAL_INVALID {
			if override := origin.material_override.id;
			   override != Core.ASSET_INVALID {
				if rec := Core.asset_get(loader.db, override); rec != nil && rec.state != .Failed {
					_ = Core.asset_request(loader.db, override)
				}
			}
		} else {
			loader_request_material_textures(loader, store, instance.gpu_material_override)
		}
	}

	// Collect candidates before mutating: deleting while iterating a map is
	// not safe.
	candidates: [dynamic]Core.Asset_ID
	defer delete(candidates)
	for asset, _ in store.model_by_asset {
		if loader.model_live_count[asset] > 0 do continue
		last := loader.model_last_used[asset] // 0 when never referenced
		if frame <= last + MODEL_UNREFERENCED_GRACE_FRAMES do continue
		append(&candidates, asset)
	}
	if len(candidates) == 0 {
		// Still age materials/textures even when no model is evictable.
		if frame % RESIDENCY_SCAN_INTERVAL == 0 {
			asset_residency_evict_materials_and_textures(loader, store, gpu, frame)
		}
		return
	}

	evicted := 0
	for asset in candidates {
		if evicted >= MODEL_EVICT_PER_STEP do break
		if asset_evict_model(loader, store, backend, gpu, asset) do evicted += 1
	}

	// Materials, then textures. Textures are only evicted once no registered
	// material references them, so no material is left with a stale slot.
	if frame % RESIDENCY_SCAN_INTERVAL == 0 {
		asset_residency_evict_materials_and_textures(loader, store, gpu, frame)
	}
}

// asset_evict_model deactivates a model on the GPU, retires its arena payloads
// and unregisters its store entries. The model's allocation and mesh-allocation
// slots stay in the dense tables (marked dead) so model ids stay aligned; a
// later load appends a fresh allocation that reuses the released ranges.
@(private)
asset_evict_model :: proc(
	loader: ^Asset_Loader,
	store: ^GPU_Resource_Store,
	backend: ^GPU_Backend,
	gpu: ^GPU_Scene,
	asset: Core.Asset_ID,
) -> bool {
	model_id := gpu_model_find(store, asset)
	if model_id == GPU_MODEL_INVALID do return false
	model := gpu_model_get(store, model_id)
	if model == nil do return false

	// Deactivate first so no culling dispatch can emit draws for geometry that
	// is about to be freed.
	if int(model_id) < len(gpu.model_addresses.data) {
		gpu.model_addresses.data[u32(model_id)].is_ready = 0
		gpu_scene_mark_asset_dirty(gpu, .Model_Address)
	}
	// Any copies still queued for this model are abandoned; clearing the counter
	// stops a later release from re-publishing an evicted address table.
	delete_key(&gpu.pending_model_uploads, model_id)
	alloc_index := int(model_id) - 1
	if alloc_index >= 0 && alloc_index < len(gpu.model_allocations.data) {
		alloc := &gpu.model_allocations.data[alloc_index]
		// max_instances == 0 marks the allocation dead: the range assigner skips
		// it, returning its instance slots to the cursor.
		alloc.max_instances = 0
		if alloc_index < len(gpu.model_instance_scales) do gpu.model_instance_scales[alloc_index] = 0
		if alloc_index < len(gpu.model_instance_bases) do gpu.model_instance_bases[alloc_index] = INVALID_INDEX
		mesh_end := alloc.mesh_alloc_offset + alloc.mesh_alloc_count
		for mi in int(alloc.mesh_alloc_offset)..<int(mesh_end) {
			if mi >= len(gpu.mesh_allocations.data) do break
			mesh_alloc := &gpu.mesh_allocations.data[mi]
			mesh_alloc.active_types = {}
			mesh_alloc.indirect_indices = {}
			mesh_alloc.instance_offsets = {}
		}
		gpu_scene_mark_asset_dirty(gpu, .Global_Model_Allocation)
		gpu_scene_mark_asset_dirty(gpu, .Global_Mesh_Allocation)
		gpu_scene_mark_asset_dirty(gpu, .Global_Indirect_Command)
	}

	// Retire the geometry once the submissions that could still read it have
	// completed on both queues. Tag with the *submitted* timeline values at
	// eviction; new frames cannot reference it because the model is deactivated
	// above and the address table is re-uploaded before this frame's culling.
	frame := loader.residency_frame + MODEL_PAYLOAD_DESTROY_DELAY
	gfx_tag: u64
	compute_tag: u64
	if backend.timeline_snapshot != nil {
		gfx_tag, compute_tag, _, _ = backend.timeline_snapshot()
	}
	for i in 0 ..< int(model.payload_count) {
		handle := model.payload_buffers[i]
		if handle == Gpu_Buffer_Handle(0) do continue
		append(&loader.retiring_payloads, Retiring_Model_Payload{
			handle      = handle,
			gfx_tag     = gfx_tag,
			compute_tag = compute_tag,
			ready_frame = frame,
		})
	}

	// Unregister the model's meshes. The mesh store is keyed by asset, so match
	// the model's dense mesh id range.
	mesh_first := u32(model.meshes_offset)
	mesh_last := mesh_first + model.meshes_count
	mesh_assets: [dynamic]Core.Asset_ID
	defer delete(mesh_assets)
	for mesh_asset, mesh_id in store.mesh_by_asset {
		if u32(mesh_id) >= mesh_first && u32(mesh_id) < mesh_last {
			append(&mesh_assets, mesh_asset)
		}
	}
	for mesh_asset in mesh_assets do _ = gpu_mesh_unregister(store, mesh_asset)

	_ = gpu_model_unregister(store, asset)
	Core.asset_mark_unloaded(loader.db, asset)
	delete_key(&loader.model_last_used, asset)
	delete_key(&loader.model_live_count, asset)
	return true
}

// gpu_material_neutral is the shader-pool entry left behind by an evicted
// material: no textures and no colour, so a stale draw samples nothing.
@(private)
gpu_material_neutral :: proc() -> Gpu_Material {
	m := Gpu_Material{}
	m.albedo_texture              = INVALID_INDEX
	m.normal_texture              = INVALID_INDEX
	m.metallic_roughness_texture  = INVALID_INDEX
	m.emissive_texture            = INVALID_INDEX
	m.metalness_texture           = INVALID_INDEX
	m.roughness_texture           = INVALID_INDEX
	m.ambient_occlusion_texture   = INVALID_INDEX
	m.opacity_texture             = INVALID_INDEX
	m.clearcoat_texture           = INVALID_INDEX
	m.clearcoat_roughness_texture = INVALID_INDEX
	m.clearcoat_normal_texture    = INVALID_INDEX
	m.specular_texture            = INVALID_INDEX
	m.specular_color_texture      = INVALID_INDEX
	m.video_texture               = INVALID_INDEX
	return m
}

// asset_residency_evict_materials_and_textures ages shared resources behind the
// models that use them. Run on the amortised scan interval because it walks the
// registered model and material tables.
@(private)
asset_residency_evict_materials_and_textures :: proc(
	loader: ^Asset_Loader,
	store: ^GPU_Resource_Store,
	gpu: ^GPU_Scene,
	frame: u64,
) {
	// Reverse map so a mesh's material id resolves to its owning container.
	slot_asset := make(map[GPU_Material_ID]Core.Asset_ID, len(store.material_by_slot))
	defer delete(slot_asset)
	for key, id in store.material_by_slot do slot_asset[id] = key.asset

	// Any registered model keeps its materials alive; the model is the
	// residency unit.
	for _, model_id in store.model_by_asset {
		model := gpu_model_get(store, model_id)
		if model == nil do continue
		mesh_first := int(model.meshes_offset)
		mesh_end := mesh_first + int(model.meshes_count)
		for mi in mesh_first ..< mesh_end {
			if mi >= len(store.meshes) do break
			mat := store.meshes[mi].material
			if mat == GPU_MATERIAL_INVALID do continue
			if container, ok := slot_asset[mat]; ok {
				loader.material_last_used[container] = frame
			}
		}
	}

	// Evict material containers no registered model uses.
	mats: [dynamic]Core.Asset_ID
	defer delete(mats)
	for asset, _ in store.material_by_asset {
		last := loader.material_last_used[asset]
		if frame <= last + MATERIAL_RESIDENCY_GRACE_FRAMES do continue
		append(&mats, asset)
	}
	evicted := 0
	for asset in mats {
		if evicted >= MATERIAL_EVICT_PER_STEP do break
		if asset_evict_material(loader, store, gpu, asset) do evicted += 1
	}

	// Mark every live material's texture slots. A texture is only eligible once
	// its materials are gone, which keeps the dense material pool valid.
	for i in 1 ..< len(store.materials) {
		mat := &store.materials[i]
		if mat.texture_base_colour != GPU_TEXTURE_INVALID do loader.texture_last_used[mat.texture_base_colour] = frame
		if mat.texture_normal      != GPU_TEXTURE_INVALID do loader.texture_last_used[mat.texture_normal] = frame
		if mat.texture_orm         != GPU_TEXTURE_INVALID do loader.texture_last_used[mat.texture_orm] = frame
		if mat.texture_metallic    != GPU_TEXTURE_INVALID do loader.texture_last_used[mat.texture_metallic] = frame
		if mat.texture_roughness   != GPU_TEXTURE_INVALID do loader.texture_last_used[mat.texture_roughness] = frame
		if mat.texture_occlusion   != GPU_TEXTURE_INVALID do loader.texture_last_used[mat.texture_occlusion] = frame
		if mat.texture_emissive    != GPU_TEXTURE_INVALID do loader.texture_last_used[mat.texture_emissive] = frame
		if mat.texture_custom_0 != GPU_TEXTURE_INVALID do loader.texture_last_used[mat.texture_custom_0] = frame
	}

	tex: [dynamic]Core.Asset_ID
	defer delete(tex)
	sync.mutex_lock(&loader.pin_lock)
	for asset, id in store.texture_by_asset {
		if loader.pinned_textures[asset] do continue
		last := loader.texture_last_used[id]
		if frame <= last + TEXTURE_RESIDENCY_GRACE_FRAMES do continue
		append(&tex, asset)
	}
	sync.mutex_unlock(&loader.pin_lock)
	evicted = 0
	for asset in tex {
		if evicted >= TEXTURE_EVICT_PER_STEP do break
		if asset_evict_texture(loader, store, asset) do evicted += 1
	}
}

@(private)
asset_evict_material :: proc(
	loader: ^Asset_Loader,
	store: ^GPU_Resource_Store,
	gpu: ^GPU_Scene,
	asset: Core.Asset_ID,
) -> bool {
	if _, ok := store.material_by_asset[asset]; !ok do return false

	// Collect the container's slot ids (and its index-0 id if it is not in the
	// slot map) before unregistering clears them.
	slot_ids: [dynamic]GPU_Material_ID
	defer delete(slot_ids)
	for key, id in store.material_by_slot {
		if key.asset == asset do append(&slot_ids, id)
	}
	if id0, ok := store.material_by_asset[asset]; ok {
		found := false
		for id in slot_ids do if id == id0 { found = true; break }
		if !found do append(&slot_ids, id0)
	}

	// Neutralise the shader-pool entries so a stale draw samples nothing, then
	// drop their dense mappings so a reload appends fresh entries.
	changed := false
	for id in slot_ids {
		if dense, ok := gpu.material_dense[id]; ok {
			if int(dense) < len(gpu.materials.data) {
				gpu.materials.data[dense] = gpu_material_neutral()
				append(&gpu.material_free, dense)
				changed = true
			}
			delete_key(&gpu.material_dense, id)
		}
	}
	if changed do gpu_scene_mark_asset_dirty(gpu, .Material_Pool)

	_ = gpu_material_unregister(store, asset)
	Core.asset_mark_unloaded(loader.db, asset)
	delete_key(&loader.material_last_used, asset)
	return true
}

@(private)
asset_evict_texture :: proc(
	loader: ^Asset_Loader,
	store: ^GPU_Resource_Store,
	asset: Core.Asset_ID,
) -> bool {
	id, ok := store.texture_by_asset[asset]
	if !ok do return false
	_ = gpu_texture_unregister(store, asset)
	delete_key(&loader.texture_last_used, id)
	Core.asset_mark_unloaded(loader.db, asset)
	return true
}

// asset_loader_step processes queued assets in dependency order. Returns the
// number of assets that reached Ready this step.
asset_loader_step :: proc(
	loader: ^Asset_Loader,
	store: ^GPU_Resource_Store,
	backend: ^GPU_Backend,
	gpu: ^GPU_Scene,
	scene: ^Render_Scene = nil,
) -> int {
	if loader == nil || !loader.initialized do return 0
	if !Core.asset_db_is_valid(loader.db) do return 0


	if backend == nil || backend.create_asset_buffer == nil do return 0
	if !gpu_store_is_valid(store) do return 0

	budget := Loader_Budget{bytes = 0, start = time.tick_now()}
	loaded := 0

	// Skin clip residency follows the instance table the scene update built this
	// frame: referenced clips upload, unreferenced ones age out and unload.
	gpu_skin_residency_step(backend, gpu)

	// Model residency drives asset requests and eviction from the visible
	// instance set, replacing the old eager request-everything pass.
	asset_residency_step(loader, store, backend, gpu, scene)

	// Nothing queued and no reduced-mip upgrades waiting: skip the three full
	// record scans (and the upload batch) entirely. has_pending is O(1) once the
	// cached answer matches the DB generation, so an idle scene pays almost
	// nothing here.
	if !asset_loader_has_pending(loader) && len(loader.texture_upgrades) == 0 do return 0

	// Derive this step's per-texture mip cap from the device-local VRAM headroom
	// so a texture-heavy map admits reduced mips instead of exhausting the device.
	loader_refresh_texture_memory_budget(loader)

	// One submission for every upload this step performs, so a scene load does not
	// flood the validation submission count with one submit per texture.
	upload_batch := backend.begin_upload_batch != nil && backend.begin_upload_batch()

	texture_batch := Texture_Batch{}
	defer {
		for &item in texture_batch.items {
			if item.data != nil do delete(item.data, loader.allocator)
		}
		delete(texture_batch.items)
	}

	// Replace reduced-mip copies admitted under pressure in earlier steps before
	// staging new work, so upgrades do not compete with first-time uploads.
	if loader.texture_atlas_enabled {
		if loader_stage_texture_upgrades(loader, store, backend, &texture_batch) > 0 {
			if upgraded := loader_flush_texture_batch(loader, store, backend, &texture_batch); upgraded > 0 {
				loaded += upgraded
				// The material pool still points at the replaced reduced copies.
				_ = gpu_scene_refresh_material_textures(gpu, store)
			}
		}
	}

	// Pass 1: textures (leaf assets), then pack them into atlases before the
	// material pass resolves texture references.
	loaded += loader_pass(loader, store, backend, gpu, .Texture, &budget, &texture_batch)
	if loader.texture_atlas_enabled {
		loaded += loader_flush_texture_batch(loader, store, backend, &texture_batch)
	}
	// Pass 2: materials. Registration parses one shared .bmat and only packs
	// texture refs; it uploads nothing, so give it its own budget. A frame spent
	// uploading textures must not starve the pass that registers the material
	// containers models depend on.
	material_budget := Loader_Budget{start = time.tick_now()}
	loaded += loader_pass(loader, store, backend, gpu, .Material, &material_budget)
	// Pass 3: models. The gather stage already decoded and packed the queued
	// models on the worker pool, so this step only allocates arenas, queues the
	// copies and registers the GPU tables. Budgeted separately so a flood of
	// texture uploads cannot starve model registration.
	model_budget := Loader_Budget{start = time.tick_now()}
	loaded += loader_commit_models(loader, store, backend, gpu, &model_budget)
	budget.bytes += material_budget.bytes + model_budget.bytes

	if upload_batch && backend.flush_upload_batch != nil {
		_ = backend.flush_upload_batch()
	}

	if loaded > 0 {
		fmt.printfln("[BF_GPU] asset loader: %d asset(s) ready (%d bytes)", loaded, budget.bytes)
	}
	loader_report_arena_stats_if_settled(loader)
	return loaded
}

@(private)
loader_pass :: proc(
	loader: ^Asset_Loader,
	store: ^GPU_Resource_Store,
	backend: ^GPU_Backend,
	gpu: ^GPU_Scene,
	type: Core.Asset_Type,
	budget: ^Loader_Budget,
	texture_batch: ^Texture_Batch = nil,
) -> int {
	db := loader.db
	loaded := 0
	count := len(db.records)
	for index in 0 ..< count {
		if budget_exhausted(budget, loader.budget_bytes, loader.budget_ms) do break
		record := &db.records[index]
		if record.type != type do continue
		if record.state != .Queued do continue
		if record.id == Core.ASSET_INVALID do continue

		// Snapshot identity before any loader call: loading internes sources, which
		// appends to db.records and can reallocate it, dangling `record`.
		record_id := record.id
		record_generation := record.generation

		// Do not retry a known failure until the record itself changes (the record
		// generation, not the database generation).
		if last, failed := loader.failed_generation[record_id]; failed {
			if last == record_generation do continue
			delete_key(&loader.failed_generation, record_id)
		}

		result := Loader_Result.Pending
		size := u64(0)
		#partial switch type {
		case .Texture:
			if loader.texture_atlas_enabled && texture_batch != nil {
				result, size = loader_stage_texture(loader, store, backend, texture_batch, record, budget)
			} else {
				result, size = loader_load_texture(loader, store, backend, record)
			}
		case .Material:
			result, size = loader_load_material(loader, store, gpu, record)
		case .Mesh:
			// Mesh GPU payloads are owned by the model block.
			result = .Ready
		case:
			// Not streamed by the renderer yet; do not spin on it.
			continue
		}

		switch result {
		case .Ready:
			// Only committed payloads count against the byte budget; a Pending
			// retry re-reads its file but must not starve the queue.
			budget.bytes += size
			Core.asset_mark_ready(db, record_id)
			loaded += 1
		case .Pending:
			// Leave the record Queued so the next step retries it. Do not
			// memoize: the dependency may land on the very next pass.
		case .Failed:
			// loader_fail memoized the record generation; nothing else
			// to do here.
		}
	}
	return loaded
}

// queue_asset_upload hands a finished payload to the next frame's upload pass.
// The loader runs after the current frame's copy commands are recorded, so
// copying here would touch an in-flight command buffer; deferring one frame is
// invisible because the upload pass runs before any culling / shading dispatch.
queue_asset_upload :: proc(gpu: ^GPU_Scene, buffer: Gpu_Buffer_Handle, data: []u8) -> bool {
	if gpu == nil || buffer == Gpu_Buffer_Handle(0) || len(data) == 0 do return false
	owned := make([]u8, len(data), gpu.allocator)
	copy(owned, data)
	append(&gpu.pending_asset_uploads, Pending_Asset_Upload {
		buffer = buffer,
		data   = owned,
	})
	return true
}

@(private)
loader_fail :: proc(loader: ^Asset_Loader, id: Core.Asset_ID, source: string, message: string) {
	fmt.printfln("[BF_GPU] asset FAILED %q: %s", source, message)
	Core.asset_mark_failed(loader.db, id, message)
	// Memoize the record generation the asset failed with; it is not retried until
	// something explicitly touches the record again.
	if refreshed := Core.asset_get(loader.db, id); refreshed != nil {
		loader.failed_generation[id] = refreshed.generation
	}
}

// -------------------------------
// File helpers.
// -------------------------------

@(private)
asset_root_path :: proc(loader: ^Asset_Loader, source: string) -> (path: string, ok: bool) {
	if len(source) == 0 do return "", false
	if !Core.asset_source_is_safe(source) do return "", false
	if len(loader.root) == 0 do return source, true
	joined, err := filepath.join({loader.root, source}, loader.allocator)
	if err != nil do return "", false
	return joined, true
}

// split_model_cell_source splits an optional "<file>#<index>" cell address off a
// model source. A merged .bmodel stores one BMODEL_Model entry per spatial cell;
// the map references each as "<source>#<index>". With no suffix, the index is 0
// and the returned file source is the input unchanged.
@(private)
split_model_cell_source :: proc(source: string) -> (file_source: string, cell_index: u32) {
	hash := strings.last_index_byte(source, '#')
	if hash <= 0 || hash + 1 >= len(source) do return source, 0
	value: u32
	for c in source[hash + 1:] {
		if c < '0' || c > '9' do return source, 0
		value = value * 10 + u32(c - '0')
	}
	return source[:hash], value
}

@(private)
read_asset_file :: proc(loader: ^Asset_Loader, source: string) -> (out_data: []u8, out_path: string, ok: bool) {
	// Prefetch is keyed by source; take before resolving so a gathered file skips
	// the path join (and the upload step never touches the disk for it).
	if prefetched, found := loader_take_prefetched(loader, source); found {
		resolved, path_ok := asset_root_path(loader, source)
		if !path_ok {
			delete(prefetched, loader.prefetch_alloc)
			return nil, "", false
		}
		data := make([]u8, len(prefetched), loader.allocator)
		copy(data, prefetched)
		delete(prefetched, loader.prefetch_alloc)
		return data, resolved, true
	}
	resolved, path_ok := asset_root_path(loader, source)
	if !path_ok do return nil, "", false
	file_data, err := os.read_entire_file(resolved, loader.allocator)
	if err != nil {
		if len(resolved) > 0 do delete(resolved, loader.allocator)
		return nil, "", false
	}
	return file_data, resolved, true
}

// loader_read_bmesh returns the shared bytes for a .bmesh, reading and caching
// the file on first use. The returned slice is owned by the loader; callers
// must not free it. `newly_read` is true only on the first read, so the
// streaming budget charges the shared payload once instead of once per model.
@(private)
loader_read_bmesh :: proc(
	loader: ^Asset_Loader,
	source: string,
) -> (data: []u8, ok: bool, newly_read: bool) {
	resolved, path_ok := asset_root_path(loader, source)
	if !path_ok do return nil, false, false
	defer delete(resolved, loader.allocator)

	sync.mutex_lock(&loader.bmesh_lock)
	defer sync.mutex_unlock(&loader.bmesh_lock)

	if cached, found := loader.bmesh_cache[resolved]; found do return cached, true, false

	file_data: []u8
	if prefetched, found := loader_take_prefetched(loader, source); found {
		file_data = make([]u8, len(prefetched), loader.allocator)
		copy(file_data, prefetched)
		delete(prefetched, loader.prefetch_alloc)
	} else {
		read, err := os.read_entire_file(resolved, loader.allocator)
		if err != nil do return nil, false, false
		file_data = read
	}
	loader.bmesh_cache[strings.clone(resolved, loader.allocator)] = file_data
	return file_data, true, true
}

// loader_get_bmesh_view parses a shared .bmesh once and caches the view keyed
// by its source. The returned view borrows the cached arrays; callers must not
// destroy it.
@(private)
loader_get_bmesh_view :: proc(
	loader: ^Asset_Loader,
	source: string,
	data: []u8,
) -> (view: formats.Bmesh_View, ok: bool) {
	sync.mutex_lock(&loader.bmesh_lock)
	defer sync.mutex_unlock(&loader.bmesh_lock)
	if cached, found := loader.bmesh_views[source]; found do return cached, true
	parsed, parse_ok := formats.bmesh_view_parse(data, loader.allocator)
	if !parse_ok do return {}, false
	loader.bmesh_views[strings.clone(source, loader.allocator)] = parsed
	return parsed, true
}

// loader_read_bmodel returns the shared bytes for a merged .bmodel, reading and
// caching the file on first use. Every cell ("<source>#<index>") of one merged
// file shares this allocation, so the file is read once instead of once per
// cell. `newly_read` is true only on the first read so the streaming budget
// charges the shared payload once; `shared` is false when the file is not a
// .bmodel (a legacy .bmesh-as-model), in which case the returned bytes are
// owned by the caller.
@(private)
loader_read_bmodel :: proc(
	loader: ^Asset_Loader,
	source: string,
) -> (data: []u8, newly_read: bool, shared: bool, ok: bool) {
	resolved, path_ok := asset_root_path(loader, source)
	if !path_ok do return nil, false, false, false
	defer delete(resolved, loader.allocator)

	// Hold the shared-cache lock across the read so the four gather partitions
	// land on one copy: the first cell of a merged file reads it once and the
	// rest hit the cache.
	sync.mutex_lock(&loader.bmesh_lock)
	defer sync.mutex_unlock(&loader.bmesh_lock)

	if cached, found := loader.bmodel_cache[resolved]; found {
		return cached, false, true, true
	}

	file_data: []u8
	if prefetched, found := loader_take_prefetched(loader, source); found {
		file_data = make([]u8, len(prefetched), loader.allocator)
		copy(file_data, prefetched)
		delete(prefetched, loader.prefetch_alloc)
	} else {
		read, err := os.read_entire_file(resolved, loader.allocator)
		if err != nil do return nil, false, false, false
		file_data = read
	}

	// Only .bmodel files are shared across cells. Anything else keeps the legacy
	// single-mesh path, which transfers ownership of the bytes into the model.
	magic := formats.BMODEL_MAGIC
	is_bmodel := len(file_data) >= len(magic)
	if is_bmodel {
		for i in 0 ..< len(magic) {
			if file_data[i] != magic[i] {
				is_bmodel = false
				break
			}
		}
	}
	if !is_bmodel {
		return file_data, true, false, true
	}

	loader.bmodel_cache[strings.clone(resolved, loader.allocator)] = file_data
	return file_data, true, true, true
}

// loader_get_bmodel_view parses a shared merged .bmodel once and caches the
// view keyed by its file source. The returned view borrows the cached arrays;
// callers must not destroy it.
@(private)
loader_get_bmodel_view :: proc(
	loader: ^Asset_Loader,
	source: string,
	data: []u8,
) -> (view: formats.Bmodel_View, ok: bool) {
	sync.mutex_lock(&loader.bmesh_lock)
	defer sync.mutex_unlock(&loader.bmesh_lock)
	if cached, found := loader.bmodel_views[source]; found do return cached, true
	parsed, parse_ok := formats.bmodel_view_parse(data, loader.allocator)
	if !parse_ok do return {}, false
	loader.bmodel_views[strings.clone(source, loader.allocator)] = parsed
	return parsed, true
}

// -------------------------------
// Textures.
// -------------------------------

// loader_load_texture is the per-texture path: one VkImage per texture bound to
// the flat texture2D array. Used when atlas packing is disabled.
@(private)
loader_load_texture :: proc(
	loader: ^Asset_Loader,
	store: ^GPU_Resource_Store,
	backend: ^GPU_Backend,
	record: ^Core.Asset_Record,
) -> (result: Loader_Result, bytes: u64) {
	// Snapshot identity: the upload path may intern, reallocating db.records.
	record_id := record.id
	record_source := record.source

	if gpu_texture_find(store, record_id) != GPU_TEXTURE_INVALID {
		return .Ready, 0
	}

	data, path, read_ok := read_asset_file(loader, record_source)
	if !read_ok {
		loader_fail(loader, record_id, record_source, "could not read texture file")
		return .Failed, 0
	}
	defer delete(data, loader.allocator)
	defer delete(path, loader.allocator)

	view, parsed := formats.btex_view_parse(data, loader.allocator)
	if !parsed {
		loader_fail(loader, record_id, record_source, "invalid .btex payload")
		return .Failed, u64(len(data))
	}
	defer formats.btex_view_destroy(&view)

	if msg := validate_btex_mip_table(&view); len(msg) > 0 {
		loader_fail(loader, record_id, record_source, msg)
		return .Failed, u64(len(data))
	}

	format := btex_image_format(view.header.format, view.flags)
	if format == nil {
		loader_fail(loader, record_id, record_source, fmt.tprintf(
			"unsupported .btex format %d", view.header.format,
		))
		return .Failed, u64(len(data))
	}

	cooked := Cooked_Texture_Asset {
		width     = view.header.width,
		height    = view.header.height,
		mip_count = view.header.mip_count,
		format    = format.?,
		data      = view.mip_chain,
		sampler   = btex_sampler(view.sampler),
		usage     = {.Sampled, .Transfer_Dst},
		virtual_texture = formats.btex_is_virtual(view.flags),
		sparse = formats.btex_is_virtual(view.flags),
	}
	id, error_message := gpu_asset_sync_texture_report(store, backend, record_id, &cooked, 0, nil)
	if id == GPU_TEXTURE_INVALID {
		loader_fail(loader, record_id, record_source, fmt.tprintf("texture upload failed: %s", error_message))
		return .Failed, u64(len(data))
	}
	fmt.printfln(
		"[BF_GPU] texture %q ready: %dx%d, %d mip(s), format=%d, %d bytes",
		record_source,
		view.header.width, view.header.height, view.header.mip_count,
		view.header.format, len(data),
	)
	// Gated validation of the sparse tile upload executor: re-stream the first
	// mip-0 tiles through vulkan_sparse_upload_tile at their bind_all offsets.
	// Identical output confirms the bind + copy + barrier path is correct. Only
	// meaningful on the bind-all path; streaming owns its own tiles.
	if cooked.sparse && !vulkan_vt_stream_enabled() {
		if _, has := os.lookup_env_alloc("BF_GPU_VT_SELFTEST", context.temp_allocator); has {
			if tex := gpu_texture_get(store, id); tex != nil && tex.image_id != 0 {
				done, st_ok := vulkan_vt_stream_selftest(Gpu_Image_Handle(tex.image_id), &view, 32)
				fmt.printfln("[BF_GPU/VT] selftest: streamed %d mip0 tile(s) ok=%v", done, st_ok)
			}
		}
	}

	// Register the image with the tile streamer. The bindless slot is the key the
	// material shader will write back in its page requests, so feedback needs no
	// translation on the host side.
	if cooked.sparse && vulkan_vt_stream_initialized() {
		if tex := gpu_texture_get(store, id); tex != nil && tex.image_id != 0 && tex.bindless_index != 0xFFFFFFFF {
			tex_index := tex.bindless_index & 0x00FFFFFF
			vulkan_vt_stream_register_texture(tex_index, Gpu_Image_Handle(tex.image_id), &view)
		}
	}
	return .Ready, u64(len(data))
}

// choose_reduced_mip_start returns the first mip level to upload so the tail of
// the chain fits `budget_bytes`; 0 when the full chain already fits or cannot be
// reduced further.
// loader_refresh_texture_memory_budget derives this step's per-texture mip byte
// cap from the device-local VRAM headroom. 0 means "unknown; use the step byte
// budget only". A value at TEXTURE_MIP_MIN_BUDGET means VRAM is tight: admit the
// coarsest mips and skip upgrades until headroom returns.
@(private)
loader_refresh_texture_memory_budget :: proc(loader: ^Asset_Loader) {
	used, budget, ok := vulkan_device_local_budget()
	if !ok || budget == 0 {
		loader.texture_mip_budget = 0
		return
	}
	headroom := budget > used ? budget - used : 0
	if headroom <= TEXTURE_VRAM_RESERVE {
		loader.texture_mip_budget = TEXTURE_MIP_MIN_BUDGET
		return
	}
	loader.texture_mip_budget = max(
		(headroom - TEXTURE_VRAM_RESERVE) / TEXTURE_VRAM_SHARE,
		TEXTURE_MIP_MIN_BUDGET,
	)
}

@(private)
choose_reduced_mip_start :: proc(view: ^formats.Btex_View, budget_bytes: u64) -> int {
	mip_count := int(view.header.mip_count)
	if mip_count <= 1 || budget_bytes == 0 do return 0
	total: u64
	for level in 0 ..< mip_count do total += u64(view.mips[level].size)
	if total <= budget_bytes do return 0
	for start in 1 ..< mip_count {
		remaining: u64
		for level in start ..< mip_count do remaining += u64(view.mips[level].size)
		if remaining <= budget_bytes do return start
	}
	// Even the smallest mip exceeds the budget; keep a valid one-level chain.
	return mip_count - 1
}

@(private)
loader_stage_texture :: proc(
	loader: ^Asset_Loader,
	store: ^GPU_Resource_Store,
	backend: ^GPU_Backend,
	batch: ^Texture_Batch,
	record: ^Core.Asset_Record,
	budget: ^Loader_Budget,
	force_full: bool = false,
) -> (result: Loader_Result, bytes: u64) {
	// Snapshot identity: the upload path may intern, reallocating db.records.
	record_id := record.id
	record_source := record.source

	// An upgrade re-stages over an already-registered reduced copy, so the
	// "already loaded" short-circuit must not apply to it.
	if !force_full && gpu_texture_find(store, record_id) != GPU_TEXTURE_INVALID {
		return .Ready, 0
	}
	if batch == nil do return .Pending, 0

	data, path, read_ok := read_asset_file(loader, record_source)
	if !read_ok {
		loader_fail(loader, record_id, record_source, "could not read texture file")
		return .Failed, 0
	}
	defer delete(data, loader.allocator)
	defer delete(path, loader.allocator)

	view, parsed := formats.btex_view_parse(data, loader.allocator)
	if !parsed {
		loader_fail(loader, record_id, record_source, "invalid .btex payload")
		return .Failed, u64(len(data))
	}
	defer formats.btex_view_destroy(&view)

	// Validate the mip table before the GPU sees it so a malformed table fails
	// with a message that names the level and expected byte count.
	if msg := validate_btex_mip_table(&view); len(msg) > 0 {
		loader_fail(loader, record_id, record_source, msg)
		return .Failed, u64(len(data))
	}

	format := btex_image_format(view.header.format, view.flags)
	if format == nil {
		loader_fail(loader, record_id, record_source, fmt.tprintf(
			"unsupported .btex format %d", view.header.format,
		))
		return .Failed, u64(len(data))
	}

	// A virtual texture takes the standalone sparse path rather than an atlas
	// layer: it needs its own image and bindless registration.
	if formats.btex_is_virtual(view.flags) {
		return loader_load_texture(loader, store, backend, record)
	}

	// Drop top mip levels when the full chain cannot fit this step's remaining
	// byte budget; the reduced copy uploads now and is queued for a full upgrade.
	start_level := 0
	if !force_full {
		remaining: u64
		if budget != nil && loader.budget_bytes > budget.bytes {
			remaining = loader.budget_bytes - budget.bytes
		}
		// Memory pressure: cap the chain by the device-local VRAM headroom so a
		// large map admits reduced mips instead of exhausting the device. The
		// upgrade pass restores full resolution once headroom returns.
		if loader.texture_mip_budget > 0 {
			remaining = loader.texture_mip_budget if remaining == 0 else min(remaining, loader.texture_mip_budget)
		}
		start_level = choose_reduced_mip_start(&view, remaining)
	}

	width := view.header.width
	height := view.header.height
	mip_count := view.header.mip_count
	chain: []u8
	if start_level > 0 {
		last := int(mip_count) - 1
		start_offset := int(view.mips[start_level].offset)
		end_offset := int(view.mips[last].offset) + int(view.mips[last].size)
		width = view.mips[start_level].width
		height = view.mips[start_level].height
		mip_count -= u32(start_level)
		chain = make([]u8, end_offset - start_offset, loader.allocator)
		copy(chain, view.mip_chain[start_offset:end_offset])
		loader.texture_upgrades[record_id] = true
	} else {
		// Copy the mip chain: the parsed view points into `data`, which is
		// released when this call returns and the batch outlives the pass.
		chain = make([]u8, len(view.mip_chain), loader.allocator)
		copy(chain, view.mip_chain)
	}

	append(&batch.items, Texture_Staging {
		asset      = record_id,
		width      = width,
		height     = height,
		mip_count  = mip_count,
		format     = format.?,
		sampler    = btex_sampler(view.sampler),
		usage      = {.Sampled, .Transfer_Dst},
		data       = chain,
		file_bytes = u64(len(data)),
		upgrading  = force_full,
		virtual_texture = formats.btex_is_virtual(view.flags),
	})
	// Account the staged payload now so the pass budget also bounds the copy.
	if budget != nil do budget.bytes += u64(len(chain))
	return .Pending, 0
}

// loader_stage_texture_upgrades queues full-chain re-uploads for textures that
// were admitted with dropped top mips in earlier steps. Capped per step because
// it deliberately bypasses the byte budget.
@(private)
loader_stage_texture_upgrades :: proc(
	loader: ^Asset_Loader,
	store: ^GPU_Resource_Store,
	backend: ^GPU_Backend,
	batch: ^Texture_Batch,
) -> int {
	if len(loader.texture_upgrades) == 0 do return 0
	// Do not spend headroom on upgrades while VRAM is tight; the reduced copies
	// stay in place until memory frees.
	if loader.texture_mip_budget == TEXTURE_MIP_MIN_BUDGET do return 0
	assets: [dynamic]Core.Asset_ID
	defer delete(assets)
	for asset in loader.texture_upgrades do append(&assets, asset)

	queued := 0
	for asset in assets {
		if queued >= TEXTURE_UPGRADE_PER_STEP do break
		record := Core.asset_get(loader.db, asset)
		if record == nil || record.state != .Ready || gpu_texture_find(store, asset) == GPU_TEXTURE_INVALID {
			// No longer resident: drop the pending upgrade; a fresh request will
			// stage it again.
			delete_key(&loader.texture_upgrades, asset)
			continue
		}
		result, _ := loader_stage_texture(loader, store, backend, batch, record, nil, true)
		if result == .Failed {
			delete_key(&loader.texture_upgrades, asset)
		} else {
			queued += 1
		}
	}
	return queued
}

// loader_flush_texture_batch packs the staged textures into atlases, marks the
// successfully registered records ready and releases the staged payloads.
@(private)
loader_flush_texture_batch :: proc(
	loader: ^Asset_Loader,
	store: ^GPU_Resource_Store,
	backend: ^GPU_Backend,
	batch: ^Texture_Batch,
) -> int {
	if batch == nil || len(batch.items) == 0 do return 0

	uploads := make([]Texture_Atlas_Upload, len(batch.items), context.temp_allocator)
	defer delete(uploads, context.temp_allocator)
	for item, index in batch.items {
		uploads[index] = Texture_Atlas_Upload {
			asset     = item.asset,
			width     = item.width,
			height    = item.height,
			mip_count = item.mip_count,
			format    = item.format,
			sampler   = item.sampler,
			usage     = item.usage,
			data      = item.data,
			virtual_texture = item.virtual_texture,
		}
	}

	_ = gpu_texture_atlas_upload_batch(store, backend, uploads)

	loaded := 0
	for &item in batch.items {
		// The atlas path can fail when a pool, descriptor slot or image view is
		// unavailable; fall back to a standalone 2D image from the staged chain.
		if gpu_texture_find(store, item.asset) == GPU_TEXTURE_INVALID {
			cooked := Cooked_Texture_Asset {
				width     = item.width,
				height    = item.height,
				mip_count = item.mip_count,
				format    = item.format,
				data      = item.data,
				sampler   = item.sampler,
				usage     = item.usage,
				virtual_texture = item.virtual_texture,
			}
			_, _ = gpu_asset_sync_texture_report(store, backend, item.asset, &cooked, 0, nil)
		}

		if gpu_texture_find(store, item.asset) != GPU_TEXTURE_INVALID {
			Core.asset_mark_ready(loader.db, item.asset)
			// A full-chain upgrade supersedes the reduced copy; stop re-staging it.
			if item.upgrading do delete_key(&loader.texture_upgrades, item.asset)
			loaded += 1
		} else if item.upgrading {
			// A failed upgrade must not fail the asset: the reduced copy is still
			// resident and valid. Drop the pending upgrade and keep what we have.
			delete_key(&loader.texture_upgrades, item.asset)
		} else {
			source := ""
			if record := Core.asset_get(loader.db, item.asset); record != nil do source = record.source
			loader_fail(loader, item.asset, source, "texture upload failed")
		}
		delete(item.data, loader.allocator)
		item.data = nil
	}
	clear(&batch.items)
	return loaded
}

// validate_btex_mip_table checks the .btex mip table against the payload and
// the format's block size; empty string when consistent.
@(private)
validate_btex_mip_table :: proc(view: ^formats.Btex_View) -> string {
	if view == nil do return "missing .btex view"
	mip_count := int(view.header.mip_count)
	if mip_count <= 0 do return ".btex has no mip levels"
	// Vulkan guarantees at least 16 mip levels for a 2D image.
	if mip_count > 16 {
		return fmt.tprintf(".btex declares %d mip levels; the GPU supports at most 16", mip_count)
	}
	if len(view.mips) != mip_count {
		return fmt.tprintf(
			".btex header declares %d mip levels but the table holds %d entries",
			mip_count, len(view.mips),
		)
	}

	chain_len := u32(len(view.mip_chain))
	for level in 0..<mip_count {
		entry := view.mips[level]

		expected_w := max(view.header.width >> u32(level), 1)
		expected_h := max(view.header.height >> u32(level), 1)
		if entry.width != expected_w || entry.height != expected_h {
			return fmt.tprintf(
				".btex mip %d is %dx%d; expected %dx%d",
				level, entry.width, entry.height, expected_w, expected_h,
			)
		}

		expected_size := formats.btex_mip_storage_size(entry.width, entry.height, view.header.format)
		if entry.size != expected_size {
			return fmt.tprintf(
				".btex mip %d declares %d bytes; expected %d (%dx%d, format %d)",
				level, entry.size, expected_size,
				entry.width, entry.height, view.header.format,
			)
		}

		// The levels are tightly packed in the chain.
		expected_offset: u32 = 0
		for i in 0..<level {
			expected_offset += view.mips[i].size
		}
		if entry.offset != expected_offset {
			return fmt.tprintf(
				".btex mip %d starts at byte %d; expected %d",
				level, entry.offset, expected_offset,
			)
		}
		if entry.offset + entry.size > chain_len {
			return fmt.tprintf(
				".btex mip %d ends at byte %d but the mip chain is only %d bytes",
				level, entry.offset + entry.size, chain_len,
			)
		}
	}
	return ""
}

@(private)
btex_image_format :: proc(format: u32, flags: u32) -> (out: Maybe(Image_Format)) {
	srgb := flags & formats.BTEX_FLAG_SRGB != 0
	switch format {
	case formats.BTEX_FORMAT_RGBA8:
		return srgb ? Image_Format.R8G8B8A8_Srgb : Image_Format.R8G8B8A8_Unorm
	case formats.BTEX_FORMAT_BC7:
		return srgb ? Image_Format.BC7_Srgb : Image_Format.BC7_Unorm
	case formats.BTEX_FORMAT_BC5:
		return Image_Format.BC5_Unorm
	case formats.BTEX_FORMAT_BC1:
		return srgb ? Image_Format.BC1_Srgb : Image_Format.BC1_Unorm
	}
	return nil
}

@(private)
btex_sampler :: proc(s: formats.BTEX_Sampler) -> Sampler_Description {
	out := Sampler_Description {
		min_filter     = .Linear,
		mag_filter     = .Linear,
		mipmap_mode    = .Linear,
		address_u      = .Repeat,
		address_v      = .Repeat,
		address_w      = .Repeat,
		max_anisotropy = 1.0,
		min_lod        = 0.0,
		max_lod        = 0.0,
	}
	switch s.min_filter {
	case 0: out.min_filter = .Nearest
	case 1: out.min_filter = .Linear
	}
	switch s.mag_filter {
	case 0: out.mag_filter = .Nearest
	case 1: out.mag_filter = .Linear
	}
	switch s.mipmap_mode {
	case 0: out.mipmap_mode = .Nearest
	case 1: out.mipmap_mode = .Linear
	}
	out.address_u = btex_address_mode(s.address_u)
	out.address_v = btex_address_mode(s.address_v)
	out.address_w = btex_address_mode(s.address_w)
	if s.max_anisotropy > 0 do out.max_anisotropy = s.max_anisotropy
	out.min_lod = s.min_lod
	out.max_lod = s.max_lod
	return out
}

@(private)
btex_address_mode :: proc(mode: u32) -> Sampler_Address_Mode {
	switch mode {
	case 1: return .Mirrored_Repeat
	case 2: return .Clamp_To_Edge
	case 3: return .Clamp_To_Border
	}
	return .Repeat
}

// -------------------------------
// Materials.
// -------------------------------

// loader_request_material_textures queues the textures a resolved material
// references. Called when a material is bound to a mesh or an instance override
// so a shared .bmat only streams the textures its live materials actually use.
@(private)
loader_request_material_textures :: proc(
	loader: ^Asset_Loader,
	store: ^GPU_Resource_Store,
	material_id: GPU_Material_ID,
) {
	if material_id == GPU_MATERIAL_INVALID do return
	mat := gpu_material_get(store, material_id)
	if mat == nil do return
	refs := [8]Core.Asset_Ref {
		mat.source_base_colour,
		mat.source_normal,
		mat.source_orm,
		mat.source_metallic,
		mat.source_roughness,
		mat.source_occlusion,
		mat.source_emissive,
		mat.source_custom_0,
	}
	for ref in refs {
		if ref.id == Core.ASSET_INVALID do continue
		if gpu_texture_find(store, ref.id) != GPU_TEXTURE_INVALID do continue
		// A texture that failed is treated as absent rather than retried forever.
		if rec := Core.asset_get(loader.db, ref.id); rec != nil && rec.state == .Failed do continue
		_ = Core.asset_request(loader.db, ref.id)
	}
}

@(private)
loader_apply_material_container :: proc(
	loader: ^Asset_Loader,
	store: ^GPU_Resource_Store,
	gpu: ^GPU_Scene,
	record_id: Core.Asset_ID,
	record_source: string,
	request_textures: bool,
) -> (registered: int, bytes: u64, err: string) {
	data, path, read_ok := read_asset_file(loader, record_source)
	if !read_ok do return 0, 0, "could not read material file"
	defer delete(data, loader.allocator)
	defer delete(path, loader.allocator)

	view, parsed := formats.bmat_view_parse(data, loader.allocator)
	if !parsed || len(view.materials) == 0 do return 0, u64(len(data)), "invalid .bmat payload"
	defer formats.bmat_view_destroy(&view)

	// Intern every texture referenced by every material in the container so the
	// source refs resolve. Requesting is deferred: a shared .bmat can reference
	// hundreds of textures, and a fresh load pulls only the textures its bound
	// materials use. A reload requests them for the already-bound materials.
	texture_refs := make(
		[][formats.BMAT_SLOT_COUNT]Core.Asset_Ref,
		len(view.materials),
		loader.allocator,
	)
	defer delete(texture_refs, loader.allocator)

	for &material, material_index in view.materials {
		for slot in 0 ..< formats.BMAT_SLOT_COUNT {
			source := formats.bmat_texture_source(&view, &material, slot)
			if len(source) == 0 do continue
			id := Core.asset_intern(loader.db, .Texture, source)
			if id == Core.ASSET_INVALID do continue
			texture_refs[material_index][slot] = Core.Asset_Ref{id = id}
		}
	}

	for &material, material_index in view.materials {
		name := formats.bmat_material_name(&view, &material)
		cooked := Cooked_Material_Asset {
			base_colour         = mth.Vec4 {
				material.base_color_factor[0],
				material.base_color_factor[1],
				material.base_color_factor[2],
				material.base_color_factor[3],
			},
			emissive_colour     = mth.Vec3 {
				material.emissive_factor[0],
				material.emissive_factor[1],
				material.emissive_factor[2],
			},
			emissive_intensity  = material.emissive_strength,
			metalness           = material.metallic_factor,
			roughness           = material.roughness_factor,
			// The shader derives AO from the metallic-roughness texture's red
			// channel only when the material actually authored an occlusion map.
			// glTF's metallic-roughness R is otherwise unused (often 0), and
			// treating it as AO zeroed all HDR/skylight ambient for Sponza.
			ao_strength         = texture_refs[material_index][formats.BMAT_SLOT_OCCLUSION].id != 0 ? material.occlusion_strength : 0,
			subsurface_colour   = mth.Vec3 {
				material.subsurface_colour[0],
				material.subsurface_colour[1],
				material.subsurface_colour[2],
			},
			double_sided        = material.double_sided != 0,
			transparent         = material.transparent != 0,
			alpha_tested        = material.alpha_tested != 0,
			alpha_to_coverage   = material.alpha_to_coverage != 0,
			base_colour_texture = texture_refs[material_index][formats.BMAT_SLOT_BASE_COLOR],
			normal_texture      = texture_refs[material_index][formats.BMAT_SLOT_NORMAL],
			orm_texture         = texture_refs[material_index][formats.BMAT_SLOT_METALLIC_ROUGHNESS],
			metallic_texture    = texture_refs[material_index][formats.BMAT_SLOT_METALLIC],
			roughness_texture   = texture_refs[material_index][formats.BMAT_SLOT_ROUGHNESS],
			occlusion_texture   = texture_refs[material_index][formats.BMAT_SLOT_OCCLUSION],
			emissive_texture    = texture_refs[material_index][formats.BMAT_SLOT_EMISSIVE],
			custom_texture_0    = texture_refs[material_index][formats.BMAT_SLOT_CUSTOM_0],
			async_load          = material.async_load != 0,
		}
		id := gpu_asset_sync_material_slot(
			store, record_id, u32(material_index), name, &cooked,
		)
		if id == GPU_MATERIAL_INVALID do continue
		_ = gpu_scene_register_material(gpu, store, id)
		if request_textures {
			loader_request_material_textures(loader, store, id)
			loader_refresh_material_allocations(store, gpu, id)
		}
		registered += 1
	}
	if registered == 0 do return 0, u64(len(data)), "material registration failed"
	return registered, u64(len(data)), ""
}

// material_compact_class mirrors the compact draw class computed when a model's
// mesh allocations are built, so a material flag change can update in place.
// Opaque classes split static and skinned so per-class pipelines can skip the
// skinning path for static geometry; transparent keeps one blended region.
@(private)
material_compact_class :: proc(flags: u32, skinned: bool) -> u32 {
	if flags & MATERIAL_FLAG_TRANSPARENT != 0 do return COMPACT_CLASS_TRANSPARENT
	base := COMPACT_CLASS_OPAQUE_BACK
	if flags & MATERIAL_FLAG_DOUBLE_SIDED != 0 do base = COMPACT_CLASS_OPAQUE_NONE
	return skinned ? base + COMPACT_CLASS_SKINNED_OFFSET : base
}

// loader_refresh_material_allocations updates the compact material class of
// every mesh allocation that references `material_id`. Used when a rebaked
// material toggles transparent/double-sided on already-loaded models.
@(private)
loader_refresh_material_allocations :: proc(
	store: ^GPU_Resource_Store,
	gpu: ^GPU_Scene,
	material_id: GPU_Material_ID,
) {
	material := gpu_material_get(store, material_id)
	if material == nil do return
	changed := false
	for &model_alloc, alloc_index in gpu.model_allocations.data {
		model := gpu_model_get(store, GPU_Model_ID(alloc_index + 1))
		if model == nil || model.meshes_count == 0 do continue
		if model_alloc.mesh_alloc_count < ASSET_LOD_SLOTS do continue
		mesh_end := min(model.meshes_offset + model.meshes_count, u32(len(store.meshes)))
		for mesh_id in model.meshes_offset ..< mesh_end {
			if store.meshes[u32(mesh_id)].material != material_id do continue
			slot := u32(mesh_id - model.meshes_offset)
			base := int(model_alloc.mesh_alloc_offset) + int(slot) * ASSET_LOD_SLOTS
			for lod in 0 ..< ASSET_LOD_SLOTS {
				index := base + lod
				if index >= len(gpu.mesh_allocations.data) do break
				alloc := &gpu.mesh_allocations.data[index]
				skinned := (alloc.shadow_class & SHADOW_CASTER_CLASS_ANIMATED) != 0
				new_class := material_compact_class(material.flags, skinned)
				if (alloc.shadow_class & SHADOW_CASTER_CLASS_CLUSTER_PROXY) != 0 {
					new_class = COMPACT_CLASS_SHADOW_PROXY
				}
				if alloc.material_class != new_class {
					alloc.material_class = new_class
					changed = true
				}
				new_shadow_class := shadow_class_apply_material(alloc.shadow_class, material.flags)
				if alloc.shadow_class != new_shadow_class {
					alloc.shadow_class = new_shadow_class
					changed = true
				}
			}
		}
	}
	if changed do gpu_scene_mark_asset_dirty(gpu, .Global_Mesh_Allocation)
}

@(private)
loader_reload_material :: proc(
	loader: ^Asset_Loader,
	store: ^GPU_Resource_Store,
	gpu: ^GPU_Scene,
	asset: Core.Asset_ID,
) -> bool {
	record := Core.asset_get(loader.db, asset)
	if record == nil || record.type != .Material do return false
	record_source := record.source
	_, _, err := loader_apply_material_container(
		loader, store, gpu, asset, record_source, true,
	)
	if len(err) > 0 {
		fmt.printfln("[BF_GPU] material reload failed for %q: %s", record_source, err)
		return false
	}
	delete_key(&loader.failed_generation, asset)
	_ = Core.asset_mark_ready(loader.db, asset)
	return true
}

@(private)
loader_load_material :: proc(
	loader: ^Asset_Loader,
	store: ^GPU_Resource_Store,
	gpu: ^GPU_Scene,
	record: ^Core.Asset_Record,
) -> (result: Loader_Result, bytes: u64) {
	// Snapshot identity up front: interning the referenced textures appends to
	// db.records, which can reallocate / dangle `record`.
	record_id := record.id
	record_source := record.source

	if gpu_material_find(store, record_id) != GPU_MATERIAL_INVALID {
		return .Ready, 0
	}

	_, loaded_bytes, err := loader_apply_material_container(
		loader, store, gpu, record_id, record_source, false,
	)
	if len(err) > 0 {
		loader_fail(loader, record_id, record_source, err)
		return .Failed, loaded_bytes
	}
	return .Ready, loaded_bytes
}

// -------------------------------
// Models.
// -------------------------------

// MATERIAL_INDEX_INVALID marks a mesh whose material could not be located in the
// shared .bmat container; the loader then resolves by name.
MATERIAL_INDEX_INVALID :: u32(0xFFFFFFFF)

@(private)
Model_Slot :: struct {
	mesh_asset:     Core.Asset_ID,
	material_asset: Core.Asset_ID,
	// Name baked into the .bmesh submesh; resolves the material in the shared
	// .bmat container.
	material_name:  string,
	// mesh_key / material_source are owned clones produced by the decode stage so
	// the commit stage can intern the per-slot mesh and material assets without
	// borrowing the (destroyed) .bmodel view. Empty material_source means the
	// .bmodel carries no material reference for this slot.
	mesh_key:        string,
	material_source: string,
	// Material index inside the shared .bmat container (primary key; name is
	// the fallback).
	material_index: u32,
	// slot is the model-local slot the shader sees; it is stamped into every
	// packed vertex of this slot.
	slot:           u32,
	// submesh_index selects the primitive inside the shared .bmesh. A .bmodel
	// entry's `slot` field carries it.
	submesh_index:  u32,
	submesh:        formats.BMESH_Submesh_Header,
	// lods is the submesh's slice of view.lods.
	lods:           []formats.BMESH_LOD_Entry,
	// Meshlet payload (empty when the .bmesh has none). Slices borrow the
	// parsed view; the loader rebases and uploads them into the model block.
	meshlet_sub:         formats.BMESH_Meshlet_Submesh,
	meshlet_draws:       []formats.Gpu_Meshlet_Draw_Descriptor,
	meshlet_descriptors: []formats.Gpu_Meshlet_Descriptor,
	meshlet_vertices:    []u32,
	meshlet_triangles:   []u8,
	meshlet_colliders:   []formats.Gpu_Meshlet_Collider,
	meshlet_base:         u32, // model-global first descriptor
	meshlet_vertex_base:  u32, // model-global first u32 vertex index
	meshlet_triangle_base: u32, // model-global first u8 triangle index
	// use_meshlets records that this slot renders through the mesh task
	// pipeline, so its traditional index range is not uploaded.
	use_meshlets: bool,
	// has_vertex_wind marks a .bmesh carrying a per-vertex wind payload.
	has_vertex_wind: bool,
	// wind_legacy marks a pre-clump-shading 16-byte wind payload that must be
	// expanded to the current 32-byte record during upload.
	wind_legacy: bool,
	// Explicit mesh instances: per-LOD ranges into Decoded_Model.mesh_instances.
	// A base mesh can participate in different LODs with different socket sets,
	// so each baked LOD gets its own contiguous instance slice. Legacy models
	// carry one identity instance (start 0, count 1) on every LOD.
	instance_starts:    [ASSET_LOD_SLOTS]u32,
	instance_counts:    [ASSET_LOD_SLOTS]u32,
	has_instance_wind:  bool,
	// Shadow caster class derived from the material and model wind flags.
	shadow_class: u32,
	submesh_dequant: formats.Gpu_Mesh_Dequant,
	submesh_collider: formats.Gpu_Mesh_Collider,
	lod_count:      u32,
	index_count:    u32,
	bytes:          []u8,
	view:           formats.Bmesh_View,
	// owns_view marks a view this load parsed itself (legacy direct .bmesh).
	// Cached shared-bmesh views are borrowed and destroyed by the loader.
	owns_view:      bool,
	vertex_base:    u32,
	index_base:     u32, // in u32 index units
	bounds_min:     mth.Vec3,
	bounds_max:     mth.Vec3,
}

// loader_slot_vertex_wind_layout detects whether a submesh has a per-vertex
// wind payload and whether it uses the legacy 16-byte record. The section
// always covers the full model vertex array, so the layout is chosen from the
// section length vs the total vertex count rather than a submesh range.
@(private)
loader_slot_vertex_wind_layout :: proc(
	view: ^formats.Bmesh_View,
	sub_vertex_offset, sub_vertex_count: u32,
) -> (present: bool, legacy: bool) {
	count := int(sub_vertex_count)
	if count <= 0 do return false, false
	total := len(view.gpu_positions) / size_of(formats.Gpu_Vertex_Position)
	if total <= 0 || int(sub_vertex_offset) + count > total do return false, false
	if len(view.vertex_wind) == total * size_of(formats.Gpu_Vertex_Wind) {
		return true, false
	}
	if len(view.vertex_wind) == total * size_of(formats.Gpu_Vertex_Wind_V1) {
		return true, true
	}
	return false, false
}

// model_slot_bind_submesh resolves the entry's submesh index against the
// parsed .bmesh and copies the per-submesh metadata into the slot. A .bmesh
// without a SUBMESHES section is treated as one whole-file submesh.
@(private)
model_slot_bind_submesh :: proc(slot: ^Model_Slot) {
	view := &slot.view
	if len(view.submeshes) > 0 {
		if int(slot.submesh_index) >= len(view.submeshes) do slot.submesh_index = 0
		sub := view.submeshes[slot.submesh_index]
		slot.submesh = sub
		slot.material_name = formats.bmesh_string(view, sub.material_name_offset)
		if int(sub.lod_offset) + int(sub.lod_count) <= len(view.lods) {
			slot.lods = view.lods[int(sub.lod_offset):][:int(sub.lod_count)]
		} else {
			slot.lods = view.lods
		}
		if int(slot.submesh_index) < len(view.meshlet_submeshes) {
			bind_meshlet_submesh(slot, view.meshlet_submeshes[slot.submesh_index])
		}
		slot.lod_count = max(u32(sub.lod_count), 1)
	} else {
		slot.material_name = ""
		slot.lods = view.lods
		slot.lod_count = u32(max(len(view.lods), 1))
		slot.submesh = formats.BMESH_Submesh_Header {
			vertex_offset = 0,
			vertex_count  = view.info.vertex_count,
			index_offset  = 0,
			index_count   = u32(len(view.indices) / int(formats.bmesh_index_stride(view))),
			lod_offset    = 0,
			lod_count     = u32(len(view.lods)),
		}
		if len(view.meshlet_submeshes) > 0 {
			bind_meshlet_submesh(slot, view.meshlet_submeshes[0])
		}
	}

	dequant_index := int(slot.submesh_index)
	if len(view.dequants) > 0 {
		if dequant_index >= len(view.dequants) do dequant_index = len(view.dequants) - 1
		slot.submesh_dequant = view.dequants[dequant_index]
	} else {
		slot.submesh_dequant = view.dequant
	}
	collider_index := int(slot.submesh_index)
	if len(view.colliders) > 0 {
		if collider_index >= len(view.colliders) do collider_index = len(view.colliders) - 1
		slot.submesh_collider = view.colliders[collider_index]
	}
}

// bind_meshlet_submesh copies one submesh's meshlet ranges out of the parsed
// view. The ranges are submesh-local; loader_load_model rebases them.
@(private)
bind_meshlet_submesh :: proc(slot: ^Model_Slot, info: formats.BMESH_Meshlet_Submesh) {
	view := &slot.view
	slot.meshlet_sub = info

	if int(info.vertex_index_offset) + int(info.vertex_index_count) <= len(view.meshlet_vertices) {
		slot.meshlet_vertices = view.meshlet_vertices[info.vertex_index_offset:][:info.vertex_index_count]
	}
	if int(info.triangle_index_offset) + int(info.triangle_index_count) <= len(view.meshlet_triangles) {
		slot.meshlet_triangles = view.meshlet_triangles[info.triangle_index_offset:][:info.triangle_index_count]
	}
	if int(info.meshlet_offset) + int(info.meshlet_count) <= len(view.meshlet_descriptors) {
		slot.meshlet_descriptors = view.meshlet_descriptors[info.meshlet_offset:][:info.meshlet_count]
	}
	if int(info.draw_offset) + int(info.draw_count) <= len(view.meshlet_draws) {
		slot.meshlet_draws = view.meshlet_draws[info.draw_offset:][:info.draw_count]
	}
	if int(info.meshlet_offset) + int(info.meshlet_count) <= len(view.meshlet_colliders) {
		slot.meshlet_colliders = view.meshlet_colliders[info.meshlet_offset:][:info.meshlet_count]
	}
}

// Winding normalisation.
//
// Cooked assets in this project do not share one screen-space winding
// convention: some exporters emit clockwise-outward triangles. Hardware
// backface culling keeps a single side, so it is only correct once every
// submesh winds the same way relative to its stored vertex normals. These
// helpers decode the compact GPU records and decide, once per submesh, whether
// the whole index stream must be reversed. The decision is made from LOD0 and
// applied to every LOD, which keeps the levels consistent.
@(private)
WINDING_UNORM16_SCALE :: f32(1.0 / 65535.0)

@(private)
decode_packed_position :: #force_inline proc(
	v: Gpu_Vertex_Position,
	dq: formats.Gpu_Mesh_Dequant,
) -> [3]f32 {
	return {
		f32(v.packed[0] >> 16) * WINDING_UNORM16_SCALE * dq.position_scale.x + dq.position_bias.x,
		f32(v.packed[0] & 0xFFFF) * WINDING_UNORM16_SCALE * dq.position_scale.y + dq.position_bias.y,
		f32(v.packed[1] >> 16) * WINDING_UNORM16_SCALE * dq.position_scale.z + dq.position_bias.z,
	}
}

// decode_oct_normal mirrors decodeGpuNormal in Mesh.glsl so the sign test uses
// exactly the normals the fragment shader shades with.
@(private)
decode_oct_normal :: #force_inline proc(v: Gpu_Vertex_Attributes) -> [3]f32 {
	nx := f32(v.packed[0] & 0xFF) * (2.0 / 255.0) - 1.0
	ny := f32((v.packed[0] >> 8) & 0xFF) * (2.0 / 255.0) - 1.0
	n := [3]f32{nx, ny, 1.0 - abs(nx) - abs(ny)}
	if n[2] < 0 {
		n[0] = (1.0 - abs(ny)) * (1.0 if nx >= 0 else -1.0)
		n[1] = (1.0 - abs(nx)) * (1.0 if ny >= 0 else -1.0)
	}
	l := mth.vec3_len(n)
	if l > 1e-6 do return {n[0] / l, n[1] / l, n[2] / l}
	return {0, 0, 1}
}

// submesh_winding_flip reports whether the submesh's LOD0 triangles wind
// against their vertex normals. Reversing the index order of each triangle
// then aligns the mesh with the cull convention the pipeline expects.
@(private)
submesh_winding_flip :: proc(
	view: ^formats.Bmesh_View,
	dequant: formats.Gpu_Mesh_Dequant,
	lods: []formats.BMESH_LOD_Entry,
) -> bool {
	if !view.has_dequant || len(lods) == 0 do return false
	entry := lods[0]
	if entry.index_count < 3 do return false

	pos_count := len(view.gpu_positions) / size_of(Gpu_Vertex_Position)
	attr_count := len(view.gpu_attributes) / size_of(Gpu_Vertex_Attributes)
	stride := int(formats.bmesh_index_stride(view))
	if pos_count == 0 || attr_count == 0 do return false
	if int(entry.index_offset) + int(entry.index_count) * stride > len(view.indices) do return false

	pos := cast([^]Gpu_Vertex_Position)raw_data(view.gpu_positions)
	attr := cast([^]Gpu_Vertex_Attributes)raw_data(view.gpu_attributes)
	src_bytes := view.indices[int(entry.index_offset):]
	tri_count := int(entry.index_count) / 3

	agree := 0
	disagree := 0
	for t in 0 ..< tri_count {
		base := t * 3
		i0, i1, i2: int
		if stride == 2 {
			src := cast([^]u16)raw_data(src_bytes)
			i0, i1, i2 = int(src[base]), int(src[base + 1]), int(src[base + 2])
		} else {
			src := cast([^]u32)raw_data(src_bytes)
			i0, i1, i2 = int(src[base]), int(src[base + 1]), int(src[base + 2])
		}
		if max(i0, max(i1, i2)) >= pos_count do continue
		if max(i0, max(i1, i2)) >= attr_count do continue

		p0 := decode_packed_position(pos[i0], dequant)
		p1 := decode_packed_position(pos[i1], dequant)
		p2 := decode_packed_position(pos[i2], dequant)
		face := mth.vec3_cross(mth.vec3_sub(p1, p0), mth.vec3_sub(p2, p0))
		if mth.vec3_len(face) <= 1e-12 do continue

		n := decode_oct_normal(attr[i0]) + decode_oct_normal(attr[i1]) + decode_oct_normal(attr[i2])
		d := face[0] * n[0] + face[1] * n[1] + face[2] * n[2]
		if d > 0.0 do agree += 1
		else if d < 0.0 do disagree += 1
	}

	return disagree > agree
}

// Decoded_Model is one model fully decoded and packed on a gather worker,
// awaiting GPU commit on the upload stage. The CPU-heavy work (reading the
// .bmodel/.bmesh, rebasing indices, packing vertex/attribute/meshlet blobs) runs
// in the four parallel Asset_Gather systems; the upload step only allocates
// arenas, queues the copies and registers the GPU tables. Splitting here keeps
// the DB and GPU mutation serial (asset_intern appends records, so it cannot run
// on four workers) while the packing runs on the worker pool.
Decoded_Model :: struct {
	record_id:     Core.Asset_ID,
	source:        string, // owned clone of the record source
	status:        Loader_Result,
	error:         string, // owned; only meaningful when status == .Failed
	total_bytes:   u64,    // decode-side charge (file + newly read shared .bmesh)
	payload_bytes: u64,    // packed GPU payload size

	// slots owns the array and the per-slot cloned strings. slot.view borrows
	// the shared .bmesh cache (or legacy_bytes for a direct-.bmesh model).
	slots:        [dynamic]Model_Slot,
	legacy_bytes: []u8,   // owned; backs the legacy direct-.bmesh view
	skel_source:  string, // owned clone
	// socket_nodes is the .bmodel named-node table, owned. Transferred to the
	// GPU_Model on commit; freed otherwise.
	socket_nodes: []Socket_Node,
	// Explicit mesh instances (Gpu_Mesh_Instance), owned. Ordered by base slot
	// and LOD, referenced by Model_Slot.instance_starts/counts.
	mesh_instances:      []Gpu_Mesh_Instance,
	has_mesh_instances:  bool,
	has_instance_wind:   bool,

	model_flags:    u32,
	model_wind:    formats.BMODEL_Wind_Input,
	has_model_wind: bool,
	model_min:      mth.Vec3,
	model_max:      mth.Vec3,
	global_min:     mth.Vec3,
	global_max:     mth.Vec3,
	total_vertices: u32,
	total_indices:  u32,

	pos_blob:            []u8,
	attr_blob:           []u8,
	index_blob:          []u8,
	meta_blob:            []u8,
	// Float3 positions decoded for hardware ray-tracing BLAS input; empty unless
	// the device supports ray queries.
	rt_pos_blob:          []u8,
	// Per-vertex GPU wind payload (model-global vertices), empty for non-foliage.
	wind_blob:           []u8,
	meshlet_descriptors: []formats.Gpu_Meshlet_Descriptor,
	meshlet_colliders:   []formats.Gpu_Meshlet_Collider,
	meshlet_vertices:    []u32,
	meshlet_triangles:   []u8,
	meshlet_draws:       []formats.Gpu_Meshlet_Draw_Descriptor,
}

// loader_merge_bmesh_sockets appends authored static sockets from the parsed
// mesh views to the model's named-node table. Duplicate names keep the first
// entry (model nodes win, then earlier mesh slots).
@(private)
loader_merge_bmesh_sockets :: proc(
	decoded: ^Decoded_Model,
	slots: []Model_Slot,
	allocator: runtime.Allocator,
) {
	any := false
	for &slot in slots {
		if len(slot.view.sockets) > 0 {
			any = true
			break
		}
	}
	if !any do return

	nodes := make([dynamic]Socket_Node, 0, len(decoded.socket_nodes) + 4, allocator)
	for node in decoded.socket_nodes do append(&nodes, node)
	if decoded.socket_nodes != nil do delete(decoded.socket_nodes, allocator)

	for &slot in slots {
		view := &slot.view
		for sock in view.sockets {
			name := formats.asset_socket_name(view.strings, sock)
			if len(name) == 0 do continue
			duplicate := false
			for existing in nodes {
				if existing.name == name {
					duplicate = true
					break
				}
			}
			if duplicate do continue
			append(&nodes, Socket_Node {
				name  = strings.clone(name, allocator),
				local = mth.mat4_from_trs(
					{sock.position[0], sock.position[1], sock.position[2]},
					quaternion(w = sock.rotation[3], x = sock.rotation[0], y = sock.rotation[1], z = sock.rotation[2]),
					{sock.scale[0], sock.scale[1], sock.scale[2]},
				),
			})
		}
	}

	out := make([]Socket_Node, len(nodes), allocator)
	runtime.mem_copy(raw_data(out), raw_data(nodes[:]), len(nodes) * size_of(Socket_Node))
	delete(nodes)
	decoded.socket_nodes = out
}

// model_slots_destroy frees the per-slot owned strings and any owned view, then
// the array itself. Used both by a finished decode and by its failure paths so a
// partially built slot list never leaks its clones.
@(private)
model_slots_destroy :: proc(loader: ^Asset_Loader, slots: ^[dynamic]Model_Slot) {
	for &slot in slots {
		if len(slot.mesh_key) > 0 do delete(slot.mesh_key, loader.allocator)
		if len(slot.material_source) > 0 do delete(slot.material_source, loader.allocator)
		if len(slot.material_name) > 0 do delete(slot.material_name, loader.allocator)
		if slot.owns_view do formats.bmesh_view_destroy(&slot.view)
	}
	delete(slots^)
}

// decoded_model_destroy frees everything a Decoded_Model owns.
@(private)
decoded_model_destroy :: proc(loader: ^Asset_Loader, d: ^Decoded_Model) {
	if d == nil do return
	model_slots_destroy(loader, &d.slots)
	if d.legacy_bytes != nil do delete(d.legacy_bytes, loader.allocator)
	if len(d.source) > 0 do delete(d.source, loader.allocator)
	if len(d.error) > 0 do delete(d.error, loader.allocator)
	if len(d.skel_source) > 0 do delete(d.skel_source, loader.allocator)
	if d.mesh_instances != nil do delete(d.mesh_instances, loader.allocator)
	socket_nodes_destroy(d.socket_nodes, loader.allocator)
	if d.pos_blob != nil do delete(d.pos_blob, loader.allocator)
	if d.attr_blob != nil do delete(d.attr_blob, loader.allocator)
	if d.index_blob != nil do delete(d.index_blob, loader.allocator)
	if d.meta_blob != nil do delete(d.meta_blob, loader.allocator)
	if d.rt_pos_blob != nil do delete(d.rt_pos_blob, loader.allocator)
	if d.wind_blob != nil do delete(d.wind_blob, loader.allocator)
	if d.meshlet_descriptors != nil do delete(d.meshlet_descriptors, loader.allocator)
	if d.meshlet_colliders != nil do delete(d.meshlet_colliders, loader.allocator)
	if d.meshlet_vertices != nil do delete(d.meshlet_vertices, loader.allocator)
	if d.meshlet_triangles != nil do delete(d.meshlet_triangles, loader.allocator)
	if d.meshlet_draws != nil do delete(d.meshlet_draws, loader.allocator)
	d^ = {}
}

@(private)
loader_bounds_valid :: proc(bounds_min, bounds_max: [3]f32) -> bool {
	for axis in 0 ..< 3 {
		if !(bounds_max[axis] > bounds_min[axis]) do return false
		if math.is_nan(bounds_min[axis]) || math.is_nan(bounds_max[axis]) ||
		   math.is_inf(bounds_min[axis], 0) || math.is_inf(bounds_max[axis], 0) {
			return false
		}
	}
	return true
}

// loader_transform_bounds transforms an AABB by a model-space mesh-instance
// matrix so base-mesh colliders cover every socket placement.
@(private)
loader_transform_bounds :: proc(
	bounds_min, bounds_max: [3]f32,
	m: mth.Mat4,
) -> (out_min, out_max: [3]f32) {
	out_min = {1e30, 1e30, 1e30}
	out_max = {-1e30, -1e30, -1e30}
	for corner in 0 ..< 8 {
		p := mth.Vec3 {
			(corner & 1) != 0 ? bounds_max[0] : bounds_min[0],
			(corner & 2) != 0 ? bounds_max[1] : bounds_min[1],
			(corner & 4) != 0 ? bounds_max[2] : bounds_min[2],
		}
		world := mth.mat4_transform_point(m, p)
		for axis in 0 ..< 3 {
			out_min[axis] = min(out_min[axis], world[axis])
			out_max[axis] = max(out_max[axis], world[axis])
		}
	}
	return
}

@(private)
loader_collider_from_bounds :: proc(bounds_min, bounds_max: [3]f32) -> formats.Gpu_Mesh_Collider {
	center := formats.Vec3 {
		x = (bounds_min[0] + bounds_max[0]) * 0.5,
		y = (bounds_min[1] + bounds_max[1]) * 0.5,
		z = (bounds_min[2] + bounds_max[2]) * 0.5,
	}
	half := mth.Vec3 {
		(bounds_max[0] - bounds_min[0]) * 0.5,
		(bounds_max[1] - bounds_min[1]) * 0.5,
		(bounds_max[2] - bounds_min[2]) * 0.5,
	}
	return formats.Gpu_Mesh_Collider {
		center   = center,
		radius   = math.sqrt(half[0] * half[0] + half[1] * half[1] + half[2] * half[2]),
		aabb_min = formats.Vec3{x = bounds_min[0], y = bounds_min[1], z = bounds_min[2]},
		aabb_max = formats.Vec3{x = bounds_max[0], y = bounds_max[1], z = bounds_max[2]},
	}
}

// loader_expand_mesh_instances converts explicit BMODEL_Mesh_Instance records
// into per-LOD Gpu_Mesh_Instance slices. An instance carries a LOD mask so a
// socket set can shrink at higher LODs; each (base slot, LOD) range ends up
// contiguous so the culling shader can walk instanceStart..instanceStart+count.
// Each record stores its transformed model-space bounds and clipped LOD mask so
// culling can reject and select LOD per placement. It also unions the
// transformed base-mesh bounds per slot, which stays the mesh-level collider.
@(private)
loader_expand_mesh_instances :: proc(
	slots: []Model_Slot,
	explicit: []formats.BMODEL_Mesh_Instance,
	allocator: mem.Allocator,
) -> (
	instances: []Gpu_Mesh_Instance,
	has_wind: bool,
	err: string,
	ok: bool,
) {
	if len(slots) == 0 do return nil, false, "model has no mesh slots", false
	for &slot in slots {
		slot.instance_starts = {}
		slot.instance_counts = {}
		slot.has_instance_wind = false
	}
	// Snapshot each base mesh's local bounds before instance transforms overwrite
	// slot.bounds_min/max with the world-space union.
	source_min := make([][3]f32, len(slots), allocator)
	defer delete(source_min, allocator)
	source_max := make([][3]f32, len(slots), allocator)
	defer delete(source_max, allocator)
	for &slot, slot_i in slots {
		local_min := slot.bounds_min
		local_max := slot.bounds_max
		if !loader_bounds_valid(local_min, local_max) {
			local_min = {
				slot.submesh_collider.aabb_min.x,
				slot.submesh_collider.aabb_min.y,
				slot.submesh_collider.aabb_min.z,
			}
			local_max = {
				slot.submesh_collider.aabb_max.x,
				slot.submesh_collider.aabb_max.y,
				slot.submesh_collider.aabb_max.z,
			}
		}
		source_min[slot_i] = local_min
		source_max[slot_i] = local_max
	}
	masks := make([]u32, len(explicit), allocator)
	defer delete(masks, allocator)
	counts := make([]u32, len(slots) * ASSET_LOD_SLOTS, allocator)
	defer delete(counts, allocator)
	// A base mesh whose instances are all active on every available LOD (the
	// procedural identity slot of a cooked foliage model) draws the same
	// placements at every LOD. Those placements are stored once and shared by
	// all LOD slices, so the shadow compaction can swap in a coarser LOD's index
	// range while keeping the camera instance list. Per-LOD socket sets keep
	// their own range per LOD.
	slot_instances := make([]u32, len(slots), allocator)
	defer delete(slot_instances, allocator)
	slot_all_lods := make([]bool, len(slots), allocator)
	defer delete(slot_all_lods, allocator)
	for slot_i in 0 ..< len(slots) do slot_all_lods[slot_i] = true
	for raw, raw_i in explicit {
		if raw.mesh_index >= u32(len(slots)) {
			return nil, false, "mesh instance references an invalid base mesh", false
		}
		slot := &slots[int(raw.mesh_index)]
		avail := min(slot.lod_count, u32(ASSET_LOD_SLOTS))
		avail_mask: u32 = avail >= u32(ASSET_LOD_SLOTS) ? (u32(1) << ASSET_LOD_SLOTS) - 1 : (u32(1) << avail) - 1
		mask := formats.bmodel_instance_lod_mask(raw.flags) & avail_mask
		masks[raw_i] = mask
		if mask == 0 do continue
		slot_i := int(raw.mesh_index)
		slot_instances[slot_i] += 1
		if mask != avail_mask do slot_all_lods[slot_i] = false
		for lod in 0 ..< ASSET_LOD_SLOTS {
			if (mask & (u32(1) << u32(lod))) != 0 {
				counts[slot_i * ASSET_LOD_SLOTS + lod] += 1
			}
		}
	}
	shared := make([]bool, len(slots), allocator)
	defer delete(shared, allocator)
	for slot_i in 0 ..< len(slots) {
		shared[slot_i] = slot_instances[slot_i] > 0 && slot_all_lods[slot_i]
	}
	cursor := make([]u32, len(slots) * ASSET_LOD_SLOTS, allocator)
	defer delete(cursor, allocator)
	total: u32 = 0
	for slot_i in 0 ..< len(slots) {
		if shared[slot_i] {
			avail := min(slots[slot_i].lod_count, u32(ASSET_LOD_SLOTS))
			start := total
			for lod in 0 ..< ASSET_LOD_SLOTS {
				cursor[slot_i * ASSET_LOD_SLOTS + lod] = start
				slots[slot_i].instance_starts[lod] = start
				slots[slot_i].instance_counts[lod] = u32(lod) < avail ? slot_instances[slot_i] : 0
			}
			total += slot_instances[slot_i]
			continue
		}
		for lod in 0 ..< ASSET_LOD_SLOTS {
			idx := slot_i * ASSET_LOD_SLOTS + lod
			cursor[idx] = total
			slots[slot_i].instance_starts[lod] = total
			slots[slot_i].instance_counts[lod] = counts[idx]
			total += counts[idx]
		}
	}

	converted := make([]Gpu_Mesh_Instance, len(explicit), allocator)
	defer delete(converted, allocator)
	bounds_set := make([]bool, len(slots), allocator)
	defer delete(bounds_set, allocator)
	for raw, raw_i in explicit {
		slot := &slots[int(raw.mesh_index)]
		mask := masks[raw_i]
		if mask == 0 do continue

		position := mth.Vec3{raw.position[0], raw.position[1], raw.position[2]}
		scale := mth.Vec3{raw.scale[0], raw.scale[1], raw.scale[2]}
		valid := true
		for axis in 0 ..< 3 {
			if !(scale[axis] > 0) || math.is_nan(position[axis]) || math.is_nan(scale[axis]) {
				valid = false
			}
		}
		if !valid {
			return nil, false, "mesh instance has an invalid transform", false
		}
		rotation := quaternion(
			w = raw.rotation[3], x = raw.rotation[0], y = raw.rotation[1], z = raw.rotation[2],
		)
		if raw.rotation[0] * raw.rotation[0] + raw.rotation[1] * raw.rotation[1] +
		   raw.rotation[2] * raw.rotation[2] + raw.rotation[3] * raw.rotation[3] <= 1e-8 {
			rotation = quaternion(w = 1, x = 0, y = 0, z = 0)
		}
		instance_mat := mth.mat4_from_trs(position, rotation, scale)
		instance_it := mat4_from_mat3(mat3_normal_from_mat4(instance_mat))
		wind := (raw.flags & formats.BMODEL_INSTANCE_FLAG_WIND) != 0
		slot_i := int(raw.mesh_index)
		trans_min, trans_max := loader_transform_bounds(
			source_min[slot_i], source_max[slot_i], instance_mat,
		)
		dst := &converted[raw_i]
		dst.transform = instance_mat
		dst.transform_it = instance_it
		dst.wind_pivot = raw.wind_pivot
		dst.wind_packed = wind ? raw.wind_packed : 0
		dst.wind_extra = wind ? raw.wind_extra : 0
		dst.bounds_min = trans_min
		dst.bounds_max = trans_max
		dst.lod_mask = mask
		if wind {
			slot.has_instance_wind = true
			has_wind = true
		}
		if !bounds_set[slot_i] {
			slot.bounds_min = trans_min
			slot.bounds_max = trans_max
			bounds_set[slot_i] = true
		} else {
			for axis in 0 ..< 3 {
				slot.bounds_min[axis] = min(slot.bounds_min[axis], trans_min[axis])
				slot.bounds_max[axis] = max(slot.bounds_max[axis], trans_max[axis])
			}
		}
	}
	for &slot, slot_i in slots {
		if !bounds_set[slot_i] do continue
		slot.submesh_collider = loader_collider_from_bounds(slot.bounds_min, slot.bounds_max)
	}

	instances = make([]Gpu_Mesh_Instance, int(total), allocator)
	for raw, raw_i in explicit {
		mask := masks[raw_i]
		if mask == 0 do continue
		slot_i := int(raw.mesh_index)
		if shared[slot_i] {
			idx := slot_i * ASSET_LOD_SLOTS
			instances[cursor[idx]] = converted[raw_i]
			cursor[idx] += 1
			continue
		}
		for lod in 0 ..< ASSET_LOD_SLOTS {
			if (mask & (u32(1) << u32(lod))) == 0 do continue
			idx := slot_i * ASSET_LOD_SLOTS + lod
			instances[cursor[idx]] = converted[raw_i]
			cursor[idx] += 1
		}
	}
	return instances, has_wind, "", true
}

// loader_decode_model reads and packs one model on a gather worker. It performs
// no DB interning and no GPU work: the result is a CPU-only Decoded_Model the
// upload step commits later. A decode failure is reported through the returned
// status/error so the serial commit stage owns the DB mutation.
@(private)
loader_decode_model :: proc(
	loader: ^Asset_Loader,
	store: ^GPU_Resource_Store,
	gpu: ^GPU_Scene,
	record: ^Core.Asset_Record,
	meshlets_enabled: bool,
) -> (decoded: Decoded_Model) {
	record_id := record.id
	record_source := record.source
	// A merged .bmodel carries one BMODEL_Model per spatial cell; the map
	// addresses a cell with a "#<index>" suffix on the shared source. Resolve the
	// file part for I/O and decode only the referenced cell.
	file_source, cell_index := split_model_cell_source(record_source)

	decoded.record_id = record_id
	decoded.source = strings.clone(record_source, loader.allocator)
	decoded.status = .Ready
	decoded.model_min = mth.Vec3{1e30, 1e30, 1e30}
	decoded.model_max = mth.Vec3{-1e30, -1e30, -1e30}
	decoded.global_min = mth.Vec3{1e30, 1e30, 1e30}
	decoded.global_max = mth.Vec3{-1e30, -1e30, -1e30}

	if gpu_model_find(store, record_id) != GPU_MODEL_INVALID {
		// Already resident (a reload edge can requeue without evicting); the empty
		// slot set makes the commit a no-op.
		return
	}

	// Merged .bmodel bytes are shared (and owned) by the loader's cache, so the
	// whole file is read and parsed once for all of its cells. A legacy
	// .bmesh-as-model read is owned by this call and transferred below.
	model_bytes, newly_read, shared, read_ok := loader_read_bmodel(loader, file_source)
	if !read_ok {
		decoded.status = .Failed
		decoded.error = strings.clone("could not read model file", loader.allocator)
		return
	}
	keep_bytes := false
	defer if !keep_bytes && !shared { delete(model_bytes, loader.allocator) }

	slots := make([dynamic]Model_Slot, 0, 8, loader.allocator)
	keep_slots := false
	defer if !keep_slots {
		model_slots_destroy(loader, &slots)
		// A legacy model transfers the parsed view's backing bytes here; if the
		// decode fails after that, free them with the slot list.
		if keep_bytes && decoded.legacy_bytes != nil {
			delete(decoded.legacy_bytes, loader.allocator)
			decoded.legacy_bytes = nil
		}
	}

	// Charge the shared merged file once, not once per cell; otherwise a 281 MB
	// file exhausts the whole step budget for every cell it holds.
	total_bytes: u64
	if newly_read do total_bytes = u64(len(model_bytes))

	// The view is owned by the loader's cache (shared files) or parsed locally
	// (legacy files); only the legacy branch transfers the backing bytes.
	view: formats.Bmodel_View
	bmodel_parsed: bool
	if shared do view, bmodel_parsed = loader_get_bmodel_view(loader, file_source, model_bytes)
	if bmodel_parsed {
		decoded.skel_source = strings.clone(formats.bmodel_skeleton_source(&view, int(cell_index)), loader.allocator)
		// Retain the named node table for static sockets. Node locals are already
		// relative to the model root (the cook re-roots at the mesh node).
		if len(view.nodes) > 0 {
			nodes := make([]Socket_Node, len(view.nodes), loader.allocator)
			for n, i in view.nodes {
				if name := formats.bmodel_node_name(&view, i); len(name) > 0 {
					nodes[i].name = strings.clone(name, loader.allocator)
				}
				nodes[i].local = mth.mat4_from_trs(
					{n.position[0], n.position[1], n.position[2]},
					quaternion(w = n.rotation[3], x = n.rotation[0], y = n.rotation[1], z = n.rotation[2]),
					{n.scale[0], n.scale[1], n.scale[2]},
				)
			}
			decoded.socket_nodes = nodes
		}
		if len(view.models) == 0 {
			decoded.status = .Failed
			decoded.error = strings.clone("empty .bmodel", loader.allocator)
			decoded.total_bytes = total_bytes
			return
		}
		if int(cell_index) >= len(view.models) {
			decoded.status = .Failed
			decoded.error = strings.clone("model cell index is out of range", loader.allocator)
			decoded.total_bytes = total_bytes
			return
		}
		model := view.models[cell_index]
		decoded.model_flags = model.flags
		if wind, has_wind := formats.bmodel_wind(&view); has_wind {
			decoded.model_wind = wind
			decoded.has_model_wind = true
		}
		decoded.model_min = mth.Vec3{model.bounds_min[0], model.bounds_min[1], model.bounds_min[2]}
		decoded.model_max = mth.Vec3{model.bounds_max[0], model.bounds_max[1], model.bounds_max[2]}

		for entry, entry_index in view.meshes[model.mesh_offset:][:model.mesh_count] {
			source := formats.bmodel_mesh_source(&view, entry)
			mesh_bytes, mesh_ok, mesh_new := loader_read_bmesh(loader, source)
			if !mesh_ok {
				decoded.status = .Failed
				decoded.error = strings.clone("could not read a referenced .bmesh", loader.allocator)
				decoded.total_bytes = total_bytes
				return
			}
			// Charge the shared .bmesh only when it is first read. Charging it per
			// model throttled a large map to one model per frame.
			if mesh_new do total_bytes += u64(len(mesh_bytes))

			mesh_view, mesh_parsed := loader_get_bmesh_view(loader, source, mesh_bytes)
			if !mesh_parsed {
				decoded.status = .Failed
				decoded.error = strings.clone("invalid .bmesh payload in model", loader.allocator)
				decoded.total_bytes = total_bytes
				return
			}

			slot := Model_Slot {
				slot           = u32(len(slots)),
				submesh_index  = entry.slot,
				lod_count      = entry.lod_count,
				bytes          = mesh_bytes,
				material_index = entry.material_index,
				bounds_min     = mth.Vec3{entry.bounds_min[0], entry.bounds_min[1], entry.bounds_min[2]},
				bounds_max     = mth.Vec3{entry.bounds_max[0], entry.bounds_max[1], entry.bounds_max[2]},
				view           = mesh_view,
			}
			model_slot_bind_submesh(&slot)
			slot.has_vertex_wind, slot.wind_legacy = loader_slot_vertex_wind_layout(
				&mesh_view, slot.submesh.vertex_offset, slot.submesh.vertex_count,
			)
			// An explicit per-mesh material name override lets shared modular
			// meshes bind a species material slot without recooking the source.
			global_mesh_index := int(model.mesh_offset) + entry_index
			if override_name := formats.bmodel_mesh_material_name(&view, global_mesh_index);
			   len(override_name) > 0 {
				slot.material_name = override_name
			}
			// The name borrows the cached .bmesh view and the material source
			// borrows the cache-owned .bmodel view; clone both so the decoded
			// model owns them across the decode -> commit hand-off.
			slot.material_name = strings.clone(slot.material_name, loader.allocator)
			slot.mesh_key = strings.clone(fmt.tprintf("%s#%d", record_source, slot.slot), loader.allocator)
			if material_source := formats.bmodel_material_source(&view, entry);
			   len(material_source) > 0 {
				slot.material_source = strings.clone(material_source, loader.allocator)
			}
			append(&slots, slot)
		}

		// Expand explicit mesh instances (one base mesh drawn at N socket
		// transforms). Legacy models keep one identity instance per base mesh.
		explicit_instances: []formats.BMODEL_Mesh_Instance
		if len(view.mesh_instance_ranges) > 0 && int(cell_index) < len(view.mesh_instance_ranges) {
			range := view.mesh_instance_ranges[int(cell_index)]
			if int(range.offset) + int(range.count) > len(view.mesh_instances) {
				decoded.status = .Failed
				decoded.error = strings.clone("mesh instance range is out of bounds", loader.allocator)
				decoded.total_bytes = total_bytes
				return
			}
			explicit_instances = view.mesh_instances[int(range.offset):][:int(range.count)]
		}
		if len(explicit_instances) > 0 {
			instances, instance_wind, inst_err, inst_ok := loader_expand_mesh_instances(
				slots[:], explicit_instances, loader.allocator,
			)
			if !inst_ok {
				decoded.status = .Failed
				decoded.error = strings.clone(inst_err, loader.allocator)
				decoded.total_bytes = total_bytes
				return
			}
			decoded.mesh_instances = instances
			decoded.has_mesh_instances = true
			decoded.has_instance_wind = instance_wind
		} else {
			for &slot in slots {
				for lod in 0 ..< ASSET_LOD_SLOTS {
					slot.instance_starts[lod] = 0
					slot.instance_counts[lod] = 1
				}
			}
		}
	} else if shared {
		// BMODEL magic but unparseable: do not fall through to the legacy path,
		// which would transfer cache-owned bytes into the model.
		decoded.status = .Failed
		decoded.error = strings.clone("invalid .bmodel payload", loader.allocator)
		decoded.total_bytes = total_bytes
		return
	} else {
		// Legacy single-mesh model: a .bmesh source referenced directly, so an
		// un-recooked map still renders something. The parsed view borrows the
		// bytes, so ownership of the bytes transfers to the decoded model.
		mesh_view, mesh_parsed := formats.bmesh_view_parse(model_bytes, loader.allocator)
		if !mesh_parsed {
			decoded.status = .Failed
			decoded.error = strings.clone("invalid model payload (expected .bmodel or .bmesh)", loader.allocator)
			decoded.total_bytes = total_bytes
			return
		}
		keep_bytes = true
		decoded.legacy_bytes = model_bytes
		slot := Model_Slot {
			bytes      = nil, // owned by decoded.legacy_bytes
			view       = mesh_view,
			owns_view  = true,
			slot       = 0,
			lod_count  = u32(max(len(mesh_view.lods), 1)),
		}
		model_slot_bind_submesh(&slot)
		slot.has_vertex_wind, slot.wind_legacy = loader_slot_vertex_wind_layout(
			&mesh_view, slot.submesh.vertex_offset, slot.submesh.vertex_count,
		)
		slot.material_name = strings.clone(slot.material_name, loader.allocator)
		if material_source := formats.bmesh_material_source(&mesh_view);
		   len(material_source) > 0 {
			slot.material_source = strings.clone(material_source, loader.allocator)
		}
		slot.mesh_key = strings.clone(record_source, loader.allocator)
		slot.bounds_min = mth.Vec3{slot.submesh_collider.aabb_min.x, slot.submesh_collider.aabb_min.y, slot.submesh_collider.aabb_min.z}
		slot.bounds_max = mth.Vec3{slot.submesh_collider.aabb_max.x, slot.submesh_collider.aabb_max.y, slot.submesh_collider.aabb_max.z}
		for lod in 0 ..< ASSET_LOD_SLOTS {
			slot.instance_starts[lod] = 0
			slot.instance_counts[lod] = 1
		}
		decoded.model_min = slot.bounds_min
		decoded.model_max = slot.bounds_max
		fmt.printfln("[BF_GPU] model %q has no .bmodel; using legacy single-mesh layout", record_source)
		append(&slots, slot)
	}

	if len(slots) == 0 {
		decoded.status = .Failed
		decoded.error = strings.clone("model has no mesh slots", loader.allocator)
		decoded.total_bytes = total_bytes
		return
	}

	loader_merge_bmesh_sockets(&decoded, slots[:], loader.allocator)

	// Mesh shader models need cooked meshlet clusters. When the .bmesh has none
	// the mesh registers on the traditional pipeline. Wind-animated foliage and
	// instanced modular models stay on the traditional pipeline so the per-vertex
	// wind payload and per-mesh-instance transform are evaluated.
	for &slot in slots {
		slot.use_meshlets = meshlets_enabled && len(slot.meshlet_descriptors) > 0 &&
			!slot.has_vertex_wind && !decoded.has_mesh_instances
		if decoded.has_mesh_instances {
			slot.meshlet_descriptors = nil
			slot.meshlet_vertices = nil
			slot.meshlet_triangles = nil
			slot.meshlet_colliders = nil
			slot.meshlet_draws = nil
		}
	}

	// -- compute the packed layout --
	total_vertices: u32 = 0
	total_indices: u32 = 0
	for &slot in slots {
		slot.vertex_base = total_vertices
		slot.index_base = total_indices
		total_vertices += slot.submesh.vertex_count
		slot.lod_count = min(slot.lod_count, ASSET_LOD_SLOTS)
		slot.index_count = 0
		if slot.use_meshlets && !BF_GPU_STATE.vulkan.ray_tracing_available {
			// The meshlet path reads only cluster indices; leaving this slot out of
			// the shared index buffer saves the whole LOD chain's worth of VRAM.
			// With hardware ray tracing the per-LOD ranges are kept for the BLASes.
			continue
		}
		for lod_i in 0 ..< int(slot.lod_count) {
			if lod_i < len(slot.lods) do slot.index_count += slot.lods[lod_i].index_count
		}
		// The GPU index buffer is 32-bit; 16-bit cooked indices are expanded
		// while packing, so the disk format stays compact.
		total_indices += slot.index_count
	}
	for &slot in slots {
		if !slot_is_ready(&slot) {
			decoded.status = .Failed
			if !slot.view.has_dequant {
				decoded.error = strings.clone("referenced .bmesh uses the legacy vertex layout; re-cook it with the current converter", loader.allocator)
			} else {
				decoded.error = strings.clone("referenced .bmesh is missing GPU sections", loader.allocator)
			}
			decoded.total_bytes = total_bytes
			return
		}
	}

	// Meshlet bases: each slot's arrays are concatenated in slot order. The
	// descriptor / collider arrays share one index space; vertex indices and
	// triangle indices have their own.
	total_meshlets: u32 = 0
	total_meshlet_vertices: u32 = 0
	total_meshlet_triangles: u32 = 0
	for &slot in slots {
		if !meshlets_enabled || len(slot.meshlet_descriptors) == 0 {
			slot.meshlet_descriptors = nil
			slot.meshlet_vertices = nil
			slot.meshlet_triangles = nil
			slot.meshlet_colliders = nil
			slot.meshlet_draws = nil
			continue
		}
		slot.meshlet_base          = total_meshlets
		slot.meshlet_vertex_base   = total_meshlet_vertices
		slot.meshlet_triangle_base = total_meshlet_triangles
		total_meshlets          += u32(len(slot.meshlet_descriptors))
		total_meshlet_vertices   += u32(len(slot.meshlet_vertices))
		total_meshlet_triangles  += u32(len(slot.meshlet_triangles))
	}

	any_wind := false
	for &slot in slots {
		if slot.has_vertex_wind do any_wind = true
	}
	wind_bytes := 0
	if any_wind do wind_bytes = int(total_vertices) * size_of(formats.Gpu_Vertex_Wind)

	pos_bytes := int(total_vertices) * size_of(Gpu_Vertex_Position)
	attr_bytes := int(total_vertices) * size_of(Gpu_Vertex_Attributes)
	index_bytes := int(total_indices) * 4
	rt_pos_bytes := 0
	if BF_GPU_STATE.vulkan.ray_tracing_available && total_vertices > 0 {
		rt_pos_bytes = int(total_vertices) * size_of([3]f32)
	}
	collider_bytes_size := len(slots) * size_of(Gpu_Mesh_Collider)
	lod_bytes := len(slots) * ASSET_LOD_SLOTS * size_of(Gpu_LOD_Descriptor)
	dequant_bytes := len(slots) * size_of(Gpu_Mesh_Dequant)

	// Metadata is one model-owned block: colliders, LOD descriptors and the
	// dequant table share an allocation, so the address fields are base + offset.
	off_collider := 0
	off_lod := align_up(off_collider + collider_bytes_size, 16)
	off_dequant := align_up(off_lod + lod_bytes, 16)
	meta_size := align_up(off_dequant + dequant_bytes, 16)

	// Meshlet payload: descriptors / colliders share the cluster index space;
	// vertex and triangle indices have their own arrays. The draw table is laid
	// out per model slot * 4 LOD slots, matching the shader's flat index.
	meshlet_descriptor_bytes := int(total_meshlets) * size_of(formats.Gpu_Meshlet_Descriptor)
	meshlet_collider_bytes := int(total_meshlets) * size_of(formats.Gpu_Meshlet_Collider)
	meshlet_vertex_bytes := int(total_meshlet_vertices) * size_of(u32)
	meshlet_triangle_bytes := int(total_meshlet_triangles)
	meshlet_draw_bytes := 0
	if total_meshlets > 0 do meshlet_draw_bytes = len(slots) * ASSET_LOD_SLOTS * size_of(formats.Gpu_Meshlet_Draw_Descriptor)

	decoded.meshlet_descriptors = make([]formats.Gpu_Meshlet_Descriptor, int(total_meshlets), loader.allocator)
	decoded.meshlet_colliders = make([]formats.Gpu_Meshlet_Collider, int(total_meshlets), loader.allocator)
	decoded.meshlet_vertices = make([]u32, int(total_meshlet_vertices), loader.allocator)
	decoded.meshlet_triangles = make([]u8, int(total_meshlet_triangles), loader.allocator)
	meshlet_draw_count := 0
	if total_meshlets > 0 do meshlet_draw_count = len(slots) * ASSET_LOD_SLOTS
	decoded.meshlet_draws = make([]formats.Gpu_Meshlet_Draw_Descriptor, meshlet_draw_count, loader.allocator)

	for &slot, slot_i in slots {
		if len(slot.meshlet_descriptors) == 0 do continue

		for d, i in slot.meshlet_descriptors {
			dd := d
			dd.vertex_indices_offset += slot.meshlet_vertex_base
			dd.triangle_indices_offset += slot.meshlet_triangle_base
			decoded.meshlet_descriptors[int(slot.meshlet_base) + i] = dd
		}
		for c, i in slot.meshlet_colliders {
			decoded.meshlet_colliders[int(slot.meshlet_base) + i] = c
		}
		for v, i in slot.meshlet_vertices {
			decoded.meshlet_vertices[int(slot.meshlet_vertex_base) + i] = v + slot.vertex_base
		}
		// Meshlet triangles are u8 local indices; matching the traditional
		// path's winding flip keeps both pipelines facing the same way.
		flip_winding := submesh_winding_flip(&slot.view, slot.submesh_dequant, slot.lods)
		base := int(slot.meshlet_triangle_base)
		for t in 0 ..< len(slot.meshlet_triangles) {
			decoded.meshlet_triangles[base + t] = slot.meshlet_triangles[t]
		}
		if flip_winding {
			for t := base; t + 2 < base + len(slot.meshlet_triangles); t += 3 {
				decoded.meshlet_triangles[t + 1], decoded.meshlet_triangles[t + 2] =
					decoded.meshlet_triangles[t + 2], decoded.meshlet_triangles[t + 1]
			}
		}
		for lod in 0 ..< ASSET_LOD_SLOTS {
			if lod >= len(slot.meshlet_draws) do break
			draw := slot.meshlet_draws[lod]
			draw.meshlet_offset += slot.meshlet_base
			decoded.meshlet_draws[slot_i * ASSET_LOD_SLOTS + lod] = draw
		}
	}

	// Vertex / index payloads come from the persistent geometry arenas and the
	// metadata block from the descriptor arena, so the VkBuffer count stays
	// constant as models stream in. Shaders read each section by device address.
	decoded.pos_blob = make([]u8, pos_bytes, loader.allocator)
	decoded.attr_blob = make([]u8, attr_bytes, loader.allocator)
	decoded.index_blob = make([]u8, index_bytes, loader.allocator)
	decoded.meta_blob = make([]u8, meta_size, loader.allocator)
	if rt_pos_bytes > 0 {
		decoded.rt_pos_blob = make([]u8, rt_pos_bytes, loader.allocator)
	}
	if wind_bytes > 0 {
		decoded.wind_blob = make([]u8, wind_bytes, loader.allocator)
	}

	model_min := decoded.model_min
	model_max := decoded.model_max
	global_min := mth.Vec3{1e30, 1e30, 1e30}
	global_max := mth.Vec3{-1e30, -1e30, -1e30}

	// positions + attributes + indices + colliders + lod descriptors
	for &slot, slot_i in slots {
		view := &slot.view
		sub := slot.submesh
		src_count := int(sub.vertex_count)
		dst_vertex := int(slot.vertex_base)
		vertex_dst_pos := dst_vertex * size_of(Gpu_Vertex_Position)
		vertex_dst_attr := dst_vertex * size_of(Gpu_Vertex_Attributes)

		if src_count > 0 {
			src_pos_off := int(sub.vertex_offset) * size_of(Gpu_Vertex_Position)
			runtime.mem_copy(
				raw_data(decoded.pos_blob[vertex_dst_pos:]),
				raw_data(view.gpu_positions[src_pos_off:]),
				src_count * size_of(Gpu_Vertex_Position),
			)
			if len(decoded.rt_pos_blob) > 0 {
				rt_dst := cast([^][3]f32)raw_data(decoded.rt_pos_blob)
				src_positions := cast([^]Gpu_Vertex_Position)raw_data(view.gpu_positions[src_pos_off:])
				for i in 0 ..< src_count {
					rt_dst[dst_vertex + i] = decode_packed_position(src_positions[i], slot.submesh_dequant)
				}
			}
			src_attr_off := int(sub.vertex_offset) * size_of(Gpu_Vertex_Attributes)
			runtime.mem_copy(
				raw_data(decoded.attr_blob[vertex_dst_attr:]),
				raw_data(view.gpu_attributes[src_attr_off:]),
				src_count * size_of(Gpu_Vertex_Attributes),
			)
			if slot.has_vertex_wind && len(decoded.wind_blob) > 0 {
				wind_stride := size_of(formats.Gpu_Vertex_Wind)
				dst_wind_off := dst_vertex * wind_stride
				if slot.wind_legacy {
					legacy_stride := size_of(formats.Gpu_Vertex_Wind_V1)
					src_wind_off := int(sub.vertex_offset) * legacy_stride
					src_wind := cast([^]formats.Gpu_Vertex_Wind_V1)raw_data(view.vertex_wind[src_wind_off:])
					dst_wind := cast([^]formats.Gpu_Vertex_Wind)raw_data(decoded.wind_blob[dst_wind_off:])
					for i in 0 ..< src_count {
						dst_wind[i] = formats.gpu_vertex_wind_expand_v1(src_wind[i])
					}
				} else {
					src_wind_off := int(sub.vertex_offset) * wind_stride
					runtime.mem_copy(
						raw_data(decoded.wind_blob[dst_wind_off:]),
						raw_data(view.vertex_wind[src_wind_off:]),
						src_count * wind_stride,
					)
				}
			}
		}

		// Rewrite the packed mesh slot to the model-local slot the shader
		// expects. The compact layout stores it in the low 16 bits of the second
		// packed word.
		stamp_vertex_slot(cast([^]u32)raw_data(decoded.pos_blob[vertex_dst_pos:]), src_count, slot.slot)

		// Copy the submesh's LOD index ranges, rebased to model-global vertex
		// indices and expanded to 32 bits (the GPU index buffer is uint[]).
		// Meshlet slots have no traditional index range.
		if slot.use_meshlets && !BF_GPU_STATE.vulkan.ray_tracing_available do continue
		index_stride := int(formats.bmesh_index_stride(view))
		vertex_delta := i64(slot.vertex_base) - i64(sub.vertex_offset)
		flip_winding := submesh_winding_flip(view, slot.submesh_dequant, slot.lods)
		written: u32 = 0
		for lod_i in 0 ..< int(slot.lod_count) {
			if lod_i >= len(slot.lods) do break
			entry := slot.lods[lod_i]
			count := int(entry.index_count)
			if count == 0 do continue
			src_off := int(entry.index_offset)
			if src_off < 0 || src_off + count * index_stride > len(view.indices) {
				// Keep the destination cursor aligned with the LOD descriptor
				// table even when a cooked range is malformed. The reserved
				// range stays zero (degenerate triangles), so later LODs do
				// not shift under their descriptors.
				written += u32(count)
				continue
			}

			dst := cast([^]u32)raw_data(decoded.index_blob[(int(slot.index_base) + int(written)) * 4:])
			if index_stride == 2 {
				src := cast([^]u16)raw_data(view.indices[src_off:])
				for i in 0 ..< count {
					idx := u32(i64(src[i]) + vertex_delta)
					dst[i] = idx < total_vertices ? idx : 0
				}
			} else {
				src := cast([^]u32)raw_data(view.indices[src_off:])
				// Large cooked meshes use U32 indices; rebase/widen them 8 lanes at a
				// time. The u16 path stays scalar (it needs a widening the SIMD API
				// here does not expose).
				widen_rebase_u32(src, dst, count, u32(vertex_delta), total_vertices)
			}
			if flip_winding && count >= 3 {
				for t := 0; t + 2 < count; t += 3 {
					dst[t + 1], dst[t + 2] = dst[t + 2], dst[t + 1]
				}
			}
			written += u32(count)
		}

		// Collider row (one per submesh / model slot).
		collider := slot.submesh_collider
		runtime.mem_copy(
			raw_data(decoded.meta_blob[off_collider + slot_i * size_of(Gpu_Mesh_Collider):]),
			&collider,
			size_of(Gpu_Mesh_Collider),
		)

		// Per-submesh dequantization metadata; the shader scales quantized
		// position / UV fields with it.
		dequant := slot.submesh_dequant
		runtime.mem_copy(
			raw_data(decoded.meta_blob[off_dequant + slot_i * size_of(Gpu_Mesh_Dequant):]),
			&dequant,
			size_of(Gpu_Mesh_Dequant),
		)

		for axis in 0 ..< 3 {
			if slot.bounds_min[axis] < global_min[axis] do global_min[axis] = slot.bounds_min[axis]
			if slot.bounds_max[axis] > global_max[axis] do global_max[axis] = slot.bounds_max[axis]
		}
		if model_min[0] > model_max[0] {
			model_min = slot.bounds_min
			model_max = slot.bounds_max
		}
	}

	// LOD descriptors, laid out per mesh in shader-friendly order.
	{
		descriptors := cast([^]Gpu_LOD_Descriptor)raw_data(decoded.meta_blob[off_lod:])
		write := 0
		for &slot in slots {
			running: u32 = 0
			for lod_index in 0 ..< int(slot.lod_count) {
				if lod_index < len(slot.lods) {
					entry := slot.lods[lod_index]
					descriptors[write] = Gpu_LOD_Descriptor {
						index_offset  = slot.use_meshlets ? 0 : slot.index_base + running,
						index_count   = entry.index_count,
						vertex_offset = i32(slot.vertex_base),
						target_error  = entry.target_error,
					}
					running += entry.index_count
				} else {
					descriptors[write] = {}
				}
				write += 1
			}
			for _ in int(slot.lod_count) ..< ASSET_LOD_SLOTS {
				descriptors[write] = {}
				write += 1
			}
		}
	}

	decoded.total_vertices = total_vertices
	decoded.total_indices = total_indices
	decoded.model_min = model_min
	decoded.model_max = model_max
	decoded.global_min = global_min
	decoded.global_max = global_max
	decoded.payload_bytes = u64(pos_bytes + attr_bytes + index_bytes + meta_size +
		rt_pos_bytes +
		wind_bytes + meshlet_descriptor_bytes + meshlet_collider_bytes + meshlet_vertex_bytes +
		meshlet_triangle_bytes + meshlet_draw_bytes +
		len(decoded.mesh_instances) * size_of(Gpu_Mesh_Instance))
	decoded.total_bytes = total_bytes
	decoded.slots = slots
	keep_slots = true
	return
}

// loader_commit_model allocates the arena payloads, queues the copies and
// registers the GPU tables for a decoded model. It runs on the serial upload
// stage, so it is the only place a model load mutates the DB or the GPU scene.
// .Pending leaves the decoded payload in the partition list for a later retry.
@(private)
loader_commit_model :: proc(
	loader: ^Asset_Loader,
	store: ^GPU_Resource_Store,
	backend: ^GPU_Backend,
	gpu: ^GPU_Scene,
	d: ^Decoded_Model,
) -> (result: Loader_Result, bytes: u64) {
	record_id := d.record_id
	record_source := d.source
	if d.status == .Failed {
		return .Failed, d.total_bytes
	}
	if len(d.slots) == 0 {
		// Already resident; nothing to commit.
		return .Ready, 0
	}

	slots := d.slots[:]

	// Intern the per-slot mesh and material assets. Interning appends to
	// db.records, so it must run here on the serial upload stage, never on a
	// gather worker.
	for &slot in slots {
		slot.mesh_asset = Core.asset_intern(loader.db, .Mesh, slot.mesh_key)
		if len(slot.material_source) > 0 {
			slot.material_asset = Core.asset_intern(loader.db, .Material, slot.material_source)
			_ = Core.asset_request(loader.db, slot.material_asset)
		}
	}

	// A model cannot resolve its material lookups until the shared .bmat
	// container registered; defer (keep the decoded payload) instead of baking an
	// INVALID index.
	for &slot in slots {
		if slot.material_asset == Core.ASSET_INVALID do continue
		if gpu_material_find_name(store, slot.material_asset, slot.material_name) != GPU_MATERIAL_INVALID do continue
		if gpu_material_find_slot(store, slot.material_asset, 0) != GPU_MATERIAL_INVALID do continue
		if rec := Core.asset_get(loader.db, slot.material_asset); rec != nil &&
		   (rec.state == .Ready || rec.state == .Failed) {
			continue
		}
		return .Pending, d.total_bytes
	}

	// -- single node transform slab (identity) shared by all static models --
	if !loader_ensure_node_buffer(loader, backend, gpu) {
		return .Failed, d.total_bytes
	}

	// Skinned model: ingest the rig and matching clip before the geometry
	// payloads are queued, so the skin table entry is appended exactly once.
	skin_model_index := Gpu_SKIN_MODEL_ROOT
	if len(d.skel_source) > 0 {
		skin_model_index, _ = loader_load_skin(
			loader, backend, gpu, record_source,
			d.skel_source, slots, d.total_vertices,
		)
	}

	total_vertices := d.total_vertices
	total_indices := d.total_indices

	pos_bytes := len(d.pos_blob)
	attr_bytes := len(d.attr_blob)
	index_bytes := len(d.index_blob)
	rt_pos_bytes := len(d.rt_pos_blob)
	meta_size := len(d.meta_blob)
	collider_bytes_size := len(slots) * size_of(Gpu_Mesh_Collider)
	lod_bytes := len(slots) * ASSET_LOD_SLOTS * size_of(Gpu_LOD_Descriptor)
	dequant_bytes := len(slots) * size_of(Gpu_Mesh_Dequant)
	off_collider := 0
	off_lod := align_up(off_collider + collider_bytes_size, 16)
	off_dequant := align_up(off_lod + lod_bytes, 16)

	meshlet_descriptor_bytes := len(d.meshlet_descriptors) * size_of(formats.Gpu_Meshlet_Descriptor)
	meshlet_collider_bytes := len(d.meshlet_colliders) * size_of(formats.Gpu_Meshlet_Collider)
	meshlet_vertex_bytes := len(d.meshlet_vertices) * size_of(u32)
	meshlet_triangle_bytes := len(d.meshlet_triangles)
	meshlet_draw_bytes := len(d.meshlet_draws) * size_of(formats.Gpu_Meshlet_Draw_Descriptor)

	// Allocate the arena-backed payloads: positions / attributes -> Vertex arena,
	// indices -> Index arena, metadata -> Mesh_Descriptor arena. Each handle's
	// device address resolves to arena_base + suballocation offset.
	pos_buffer, pos_ok := loader_alloc_payload(
		loader, backend, record_id, record_source,
		Gpu_Buffer_Usage{.Vertex_Buffer, .Storage_Buffer, .Shader_Device_Address},
		pos_bytes,
		"vertex position buffer creation failed",
	)
	if !pos_ok do return .Failed, d.total_bytes

	attr_buffer, attr_ok := loader_alloc_payload(
		loader, backend, record_id, record_source,
		Gpu_Buffer_Usage{.Vertex_Buffer, .Storage_Buffer, .Shader_Device_Address},
		attr_bytes,
		"vertex attribute buffer creation failed",
	)
	if !attr_ok {
		if pos_buffer != Gpu_Buffer_Handle(0) do backend.destroy_buffer(pos_buffer)
		return .Failed, d.total_bytes
	}

	index_buffer, index_ok := loader_alloc_payload(
		loader, backend, record_id, record_source,
		Gpu_Buffer_Usage{.Index_Buffer, .Storage_Buffer, .Shader_Device_Address},
		index_bytes,
		"index buffer creation failed",
	)
	if !index_ok {
		if pos_buffer != Gpu_Buffer_Handle(0) do backend.destroy_buffer(pos_buffer)
		if attr_buffer != Gpu_Buffer_Handle(0) do backend.destroy_buffer(attr_buffer)
		return .Failed, d.total_bytes
	}

	meta_buffer, meta_ok := loader_alloc_payload(
		loader, backend, record_id, record_source,
		Gpu_Buffer_Usage{.Mesh_Descriptor_Data, .Storage_Buffer, .Shader_Device_Address},
		meta_size,
		"model metadata buffer creation failed",
	)
	if !meta_ok {
		if pos_buffer != Gpu_Buffer_Handle(0) do backend.destroy_buffer(pos_buffer)
		if attr_buffer != Gpu_Buffer_Handle(0) do backend.destroy_buffer(attr_buffer)
		if index_buffer != Gpu_Buffer_Handle(0) do backend.destroy_buffer(index_buffer)
		return .Failed, d.total_bytes
	}

	wind_buffer, wind_ok := loader_alloc_payload(
		loader, backend, record_id, record_source,
		Gpu_Buffer_Usage{.Vertex_Buffer, .Storage_Buffer, .Shader_Device_Address},
		len(d.wind_blob),
		"vertex wind buffer creation failed",
	)
	if !wind_ok {
		if pos_buffer != Gpu_Buffer_Handle(0) do backend.destroy_buffer(pos_buffer)
		if attr_buffer != Gpu_Buffer_Handle(0) do backend.destroy_buffer(attr_buffer)
		if index_buffer != Gpu_Buffer_Handle(0) do backend.destroy_buffer(index_buffer)
		if meta_buffer != Gpu_Buffer_Handle(0) do backend.destroy_buffer(meta_buffer)
		return .Failed, d.total_bytes
	}

	instance_bytes := len(d.mesh_instances) * size_of(Gpu_Mesh_Instance)
	instance_buffer, instance_ok := loader_alloc_payload(
		loader, backend, record_id, record_source,
		Gpu_Buffer_Usage{.Mesh_Descriptor_Data, .Storage_Buffer, .Shader_Device_Address},
		instance_bytes,
		"mesh instance buffer creation failed",
	)
	if !instance_ok {
		if pos_buffer != Gpu_Buffer_Handle(0) do backend.destroy_buffer(pos_buffer)
		if attr_buffer != Gpu_Buffer_Handle(0) do backend.destroy_buffer(attr_buffer)
		if index_buffer != Gpu_Buffer_Handle(0) do backend.destroy_buffer(index_buffer)
		if meta_buffer != Gpu_Buffer_Handle(0) do backend.destroy_buffer(meta_buffer)
		if wind_buffer != Gpu_Buffer_Handle(0) do backend.destroy_buffer(wind_buffer)
		return .Failed, d.total_bytes
	}

	rt_pos_buffer, rt_pos_ok := loader_alloc_payload(
		loader, backend, record_id, record_source,
		Gpu_Buffer_Usage{.Vertex_Buffer, .Storage_Buffer, .Shader_Device_Address},
		rt_pos_bytes,
		"ray tracing position buffer creation failed",
	)
	if !rt_pos_ok {
		if pos_buffer != Gpu_Buffer_Handle(0) do backend.destroy_buffer(pos_buffer)
		if attr_buffer != Gpu_Buffer_Handle(0) do backend.destroy_buffer(attr_buffer)
		if index_buffer != Gpu_Buffer_Handle(0) do backend.destroy_buffer(index_buffer)
		if meta_buffer != Gpu_Buffer_Handle(0) do backend.destroy_buffer(meta_buffer)
		if wind_buffer != Gpu_Buffer_Handle(0) do backend.destroy_buffer(wind_buffer)
		if instance_buffer != Gpu_Buffer_Handle(0) do backend.destroy_buffer(instance_buffer)
		return .Failed, d.total_bytes
	}

	meshlet_desc_buffer, md_ok := loader_alloc_payload(
		loader, backend, record_id, record_source,
		Gpu_Buffer_Usage{.Meshlet_Descriptor_Data, .Storage_Buffer, .Shader_Device_Address},
		meshlet_descriptor_bytes,
		"meshlet descriptor buffer creation failed",
	)
	meshlet_coll_buffer, mc_ok := loader_alloc_payload(
		loader, backend, record_id, record_source,
		Gpu_Buffer_Usage{.Meshlet_Collider_Data, .Storage_Buffer, .Shader_Device_Address},
		meshlet_collider_bytes,
		"meshlet collider buffer creation failed",
	)
	meshlet_vtx_buffer, mv_ok := loader_alloc_payload(
		loader, backend, record_id, record_source,
		Gpu_Buffer_Usage{.Meshlet_Vertex_Data, .Storage_Buffer, .Shader_Device_Address},
		meshlet_vertex_bytes,
		"meshlet vertex-index buffer creation failed",
	)
	meshlet_tri_buffer, mt_ok := loader_alloc_payload(
		loader, backend, record_id, record_source,
		Gpu_Buffer_Usage{.Meshlet_Triangle_Data, .Storage_Buffer, .Shader_Device_Address},
		meshlet_triangle_bytes,
		"meshlet triangle-index buffer creation failed",
	)
	meshlet_draw_buffer, mw_ok := loader_alloc_payload(
		loader, backend, record_id, record_source,
		Gpu_Buffer_Usage{.Meshlet_Draw_Desc_Data, .Storage_Buffer, .Shader_Device_Address},
		meshlet_draw_bytes,
		"meshlet draw descriptor buffer creation failed",
	)
	if !md_ok || !mc_ok || !mv_ok || !mt_ok || !mw_ok {
		if pos_buffer != Gpu_Buffer_Handle(0) do backend.destroy_buffer(pos_buffer)
		if attr_buffer != Gpu_Buffer_Handle(0) do backend.destroy_buffer(attr_buffer)
		if index_buffer != Gpu_Buffer_Handle(0) do backend.destroy_buffer(index_buffer)
		if meta_buffer != Gpu_Buffer_Handle(0) do backend.destroy_buffer(meta_buffer)
		if wind_buffer != Gpu_Buffer_Handle(0) do backend.destroy_buffer(wind_buffer)
		if instance_buffer != Gpu_Buffer_Handle(0) do backend.destroy_buffer(instance_buffer)
		if rt_pos_buffer != Gpu_Buffer_Handle(0) do backend.destroy_buffer(rt_pos_buffer)
		if meshlet_desc_buffer != Gpu_Buffer_Handle(0) do backend.destroy_buffer(meshlet_desc_buffer)
		if meshlet_coll_buffer != Gpu_Buffer_Handle(0) do backend.destroy_buffer(meshlet_coll_buffer)
		if meshlet_vtx_buffer != Gpu_Buffer_Handle(0) do backend.destroy_buffer(meshlet_vtx_buffer)
		if meshlet_tri_buffer != Gpu_Buffer_Handle(0) do backend.destroy_buffer(meshlet_tri_buffer)
		if meshlet_draw_buffer != Gpu_Buffer_Handle(0) do backend.destroy_buffer(meshlet_draw_buffer)
		return .Failed, d.total_bytes
	}

	// -- upload the payloads --
	// Snapshot the queue length so the copies this model enqueues can be found
	// again once its model id exists (the id is assigned after the buffers are
	// created but before the addresses are filled).
	upload_start := len(gpu.pending_asset_uploads)
	upload_ok := true
	if pos_buffer != Gpu_Buffer_Handle(0) do upload_ok &= queue_asset_upload(gpu, pos_buffer, d.pos_blob)
	if attr_buffer != Gpu_Buffer_Handle(0) do upload_ok &= queue_asset_upload(gpu, attr_buffer, d.attr_blob)
	if index_buffer != Gpu_Buffer_Handle(0) do upload_ok &= queue_asset_upload(gpu, index_buffer, d.index_blob)
	if wind_buffer != Gpu_Buffer_Handle(0) do upload_ok &= queue_asset_upload(gpu, wind_buffer, d.wind_blob)
	if instance_buffer != Gpu_Buffer_Handle(0) do upload_ok &= queue_asset_upload(gpu, instance_buffer, mem.slice_to_bytes(d.mesh_instances))
	if rt_pos_buffer != Gpu_Buffer_Handle(0) do upload_ok &= queue_asset_upload(gpu, rt_pos_buffer, d.rt_pos_blob)
	if meshlet_desc_buffer != Gpu_Buffer_Handle(0) do upload_ok &= queue_asset_upload(gpu, meshlet_desc_buffer, mem.slice_to_bytes(d.meshlet_descriptors))
	if meshlet_coll_buffer != Gpu_Buffer_Handle(0) do upload_ok &= queue_asset_upload(gpu, meshlet_coll_buffer, mem.slice_to_bytes(d.meshlet_colliders))
	if meshlet_vtx_buffer != Gpu_Buffer_Handle(0) do upload_ok &= queue_asset_upload(gpu, meshlet_vtx_buffer, mem.slice_to_bytes(d.meshlet_vertices))
	if meshlet_tri_buffer != Gpu_Buffer_Handle(0) do upload_ok &= queue_asset_upload(gpu, meshlet_tri_buffer, d.meshlet_triangles)
	if meshlet_draw_buffer != Gpu_Buffer_Handle(0) do upload_ok &= queue_asset_upload(gpu, meshlet_draw_buffer, mem.slice_to_bytes(d.meshlet_draws))
	upload_ok &= queue_asset_upload(gpu, meta_buffer, d.meta_blob)
	if !upload_ok {
		if pos_buffer != Gpu_Buffer_Handle(0) do backend.destroy_buffer(pos_buffer)
		if attr_buffer != Gpu_Buffer_Handle(0) do backend.destroy_buffer(attr_buffer)
		if index_buffer != Gpu_Buffer_Handle(0) do backend.destroy_buffer(index_buffer)
		if wind_buffer != Gpu_Buffer_Handle(0) do backend.destroy_buffer(wind_buffer)
		if instance_buffer != Gpu_Buffer_Handle(0) do backend.destroy_buffer(instance_buffer)
		if rt_pos_buffer != Gpu_Buffer_Handle(0) do backend.destroy_buffer(rt_pos_buffer)
		if meshlet_desc_buffer != Gpu_Buffer_Handle(0) do backend.destroy_buffer(meshlet_desc_buffer)
		if meshlet_coll_buffer != Gpu_Buffer_Handle(0) do backend.destroy_buffer(meshlet_coll_buffer)
		if meshlet_vtx_buffer != Gpu_Buffer_Handle(0) do backend.destroy_buffer(meshlet_vtx_buffer)
		if meshlet_tri_buffer != Gpu_Buffer_Handle(0) do backend.destroy_buffer(meshlet_tri_buffer)
		if meshlet_draw_buffer != Gpu_Buffer_Handle(0) do backend.destroy_buffer(meshlet_draw_buffer)
		backend.destroy_buffer(meta_buffer)
		loader_fail(loader, record_id, record_source, "model block queue failed")
		return .Failed, d.total_bytes
	}

	pos_address := pos_buffer != Gpu_Buffer_Handle(0) ? backend.get_device_address(pos_buffer) : u64(0)
	attr_address := attr_buffer != Gpu_Buffer_Handle(0) ? backend.get_device_address(attr_buffer) : u64(0)
	index_address := index_buffer != Gpu_Buffer_Handle(0) ? backend.get_device_address(index_buffer) : u64(0)
	wind_address := wind_buffer != Gpu_Buffer_Handle(0) ? backend.get_device_address(wind_buffer) : u64(0)
	instance_address := instance_buffer != Gpu_Buffer_Handle(0) ? backend.get_device_address(instance_buffer) : u64(0)
	rt_pos_address := rt_pos_buffer != Gpu_Buffer_Handle(0) ? backend.get_device_address(rt_pos_buffer) : u64(0)
	// Real-index draws bind the shared index arena once and use absolute
	// firstIndex values, so this model's index base inside the arena (in u32
	// units) is folded into every command. A per-asset (non-arena) index buffer
	// would break that; grow keeps index data in the arena so it should not occur.
	index_arena_base_u32: u32 = 0
	if index_buffer != Gpu_Buffer_Handle(0) && backend.get_arena_offset != nil {
		off := backend.get_arena_offset(index_buffer)
		if off == ~u64(0) {
			log.warnf(
				"[BF_GPU] model %q index buffer is not arena-routed; its real-index draw will be incorrect",
				record_source,
			)
		} else {
			index_arena_base_u32 = u32(off / 4)
		}
	}
	meta_address := backend.get_device_address(meta_buffer)
	meshlet_desc_address := meshlet_desc_buffer != Gpu_Buffer_Handle(0) ? backend.get_device_address(meshlet_desc_buffer) : u64(0)
	meshlet_coll_address := meshlet_coll_buffer != Gpu_Buffer_Handle(0) ? backend.get_device_address(meshlet_coll_buffer) : u64(0)
	meshlet_vtx_address := meshlet_vtx_buffer != Gpu_Buffer_Handle(0) ? backend.get_device_address(meshlet_vtx_buffer) : u64(0)
	meshlet_tri_address := meshlet_tri_buffer != Gpu_Buffer_Handle(0) ? backend.get_device_address(meshlet_tri_buffer) : u64(0)
	meshlet_draw_address := meshlet_draw_buffer != Gpu_Buffer_Handle(0) ? backend.get_device_address(meshlet_draw_buffer) : u64(0)
	payload_bytes := d.payload_bytes

	// GPU_Mesh entries (one per model slot).
	first_mesh := GPU_MESH_INVALID
	slot_materials := make([]GPU_Material_ID, len(slots), loader.allocator)
	defer delete(slot_materials, loader.allocator)
	fallback_reported := false
	for &slot, i in slots {
		// Material resolution: prefer the converter-recorded .bmat slot index, but
		// only when it agrees with the name; otherwise the name wins. A mismatch
		// is reported so no mesh silently binds material slot 0.
		name_id: GPU_Material_ID = GPU_MATERIAL_INVALID
		if len(slot.material_name) > 0 {
			name_id = gpu_material_find_name(store, slot.material_asset, slot.material_name)
		}
		index_id: GPU_Material_ID = GPU_MATERIAL_INVALID
		if slot.material_index != MATERIAL_INDEX_INVALID {
			index_id = gpu_material_find_slot(store, slot.material_asset, slot.material_index)
		}

		material_id: GPU_Material_ID = GPU_MATERIAL_INVALID
		resolved_by := "none"
		switch {
		case index_id != GPU_MATERIAL_INVALID && index_id == name_id:
			material_id, resolved_by = index_id, "index"
		case name_id != GPU_MATERIAL_INVALID:
			material_id, resolved_by = name_id, "name"
		case index_id != GPU_MATERIAL_INVALID:
			material_id, resolved_by = index_id, "index-only"
		}

		if material_id == GPU_MATERIAL_INVALID {
			material_id = gpu_material_find_slot(store, slot.material_asset, 0)
			resolved_by = "slot0"
			if !fallback_reported {
				fmt.printfln(
					"[BF_GPU] WARNING model %q: material %q (index %d) did not resolve; falling back to material slot 0",
					record_source, slot.material_name, slot.material_index,
				)
				fallback_reported = true
			}
		}
		slot_materials[i] = material_id
		loader_request_material_textures(loader, store, material_id)

		// Audit line: what the slot resolved to and which textures it points at.
		if material_id != GPU_MATERIAL_INVALID && int(u32(material_id)) < len(store.materials) {
			mat := &store.materials[u32(material_id)]
			fmt.printfln(
				"[BF_GPU] audit: model=%q mesh=%q slot=%d material=%q index=%d resolved=%s(%d) textures[base=%d normal=%d orm=%d emissive=%d] metal=%.2f rough=%.2f flags=0x%X",
				record_source,
				slot.material_name,
				slot.slot,
				slot.material_name,
				slot.material_index,
				resolved_by,
				u32(material_id),
				u32(mat.texture_base_colour),
				u32(mat.texture_normal),
				u32(mat.texture_orm),
				u32(mat.texture_emissive),
				mat.metalness,
				mat.roughness,
				mat.flags,
			)
		} else {
			fmt.printfln(
				"[BF_GPU] audit: model=%q mesh=%q slot=%d material=%q resolved=NONE",
				record_source, slot.material_name, slot.slot,
			)
		}

		lod_offsets: [ASSET_LOD_SLOTS]u32
		lod_counts:  [ASSET_LOD_SLOTS]u32
		lod_running: u32 = 0
		for lod in 0 ..< ASSET_LOD_SLOTS {
			if lod < int(slot.lod_count) && lod < len(slot.lods) {
				entry := slot.lods[lod]
				lod_offsets[lod] = slot.index_base + lod_running
				lod_counts[lod] = entry.index_count
				lod_running += entry.index_count
			}
		}
		gpu_mesh := GPU_Mesh {
			vertex_buffer  = 0,
			index_buffer   = 0,
			vertex_offset  = slot.vertex_base,
			index_offset   = slot.index_base,
			index_count    = slot.index_count,
			lod_index_offset = lod_offsets,
			lod_index_count  = lod_counts,
			meshlet_offset = slot.meshlet_base,
			meshlet_count  = u32(len(slot.meshlet_descriptors)),
			bounds = mth.AABB{min = slot.bounds_min, max = slot.bounds_max},
			material       = material_id,
		}
		id := gpu_mesh_register(store, slot.mesh_asset, gpu_mesh)
		if id == GPU_MESH_INVALID {
			loader_fail(loader, record_id, record_source, "mesh registration failed")
			return .Failed, d.total_bytes
		}
		if first_mesh == GPU_MESH_INVALID do first_mesh = id
		if u32(id) != u32(first_mesh) + u32(i) {
			loader_fail(loader, record_id, record_source, "mesh registration was not contiguous")
			return .Failed, d.total_bytes
		}
	}
	if first_mesh == GPU_MESH_INVALID do first_mesh = 0

	global_min := d.global_min
	global_max := d.global_max
	model := GPU_Model {
		meshes_offset = u32(first_mesh),
		meshes_count  = u32(len(slots)),
		bounds        = mth.AABB{min = global_min, max = global_max},
		flags         = d.model_flags,
		rt_positions_addr = rt_pos_address,
	}
	// Own the arena payloads so eviction can free them. A zero handle is a
	// zero-size payload and destroy_buffer treats it as a no-op.
	model.payload_buffers = {
		pos_buffer, attr_buffer, index_buffer, meta_buffer, wind_buffer,
		meshlet_desc_buffer, meshlet_coll_buffer, meshlet_vtx_buffer,
		meshlet_tri_buffer, meshlet_draw_buffer, instance_buffer, rt_pos_buffer,
	}
	model.payload_count   = 12
	model.socket_nodes    = d.socket_nodes
	d.socket_nodes        = nil
	model_id := gpu_model_register(store, record_id, model)
	if model_id == GPU_MODEL_INVALID {
		loader_fail(loader, record_id, record_source, "model registration failed")
		return .Failed, d.total_bytes
	}

	// Gate the address table's is_ready on every queued payload copy actually
	// being recorded. Tag the copies this model enqueued with its id and count
	// them; model_upload_release flips is_ready once the last one lands. Until
	// then culling skips the model, so it cannot read un-uploaded arena memory.
	queued := len(gpu.pending_asset_uploads) - upload_start
	if queued > 0 {
		gpu.pending_model_uploads[model_id] = u32(queued)
		for i in upload_start ..< len(gpu.pending_asset_uploads) {
			gpu.pending_asset_uploads[i].ready_model = model_id
		}
	}

	// GPU_Model_Addresses
	addresses := register_gpu_model_addresses(gpu, model_id)
	if addresses == nil {
		loader_fail(loader, record_id, record_source, "model address pool unavailable")
		return .Failed, d.total_bytes
	}
	center := mth.Vec3 {
		(global_min[0] + global_max[0]) * 0.5,
		(global_min[1] + global_max[1]) * 0.5,
		(global_min[2] + global_max[2]) * 0.5,
	}
	half := mth.Vec3 {
		(global_max[0] - global_min[0]) * 0.5,
		(global_max[1] - global_min[1]) * 0.5,
		(global_max[2] - global_min[2]) * 0.5,
	}
	// Model-level GPU wind parameters + per-slot shadow caster classes.
	wind_flags := d.has_model_wind ? d.model_wind.flags : u32(0)
	for &slot in slots {
		if slot.has_vertex_wind {
			wind_flags |= formats.BMODEL_WIND_FLAG_ENABLED | formats.BMODEL_WIND_FLAG_MATERIAL
		}
	}
	if d.has_instance_wind {
		wind_flags |= formats.BMODEL_WIND_FLAG_ENABLED | formats.BMODEL_WIND_FLAG_MATERIAL
	}
	for &slot in slots {
		slot.shadow_class = loader_shadow_class_for_slot(
			slot.material_name, wind_flags, skin_model_index != Gpu_SKIN_MODEL_ROOT,
		)
	}
	if len(slots) > 0 {
		classes := make([]u32, len(slots), loader.allocator)
		defer delete(classes, loader.allocator)
		for slot, i in slots do classes[i] = slot.shadow_class
		loader_apply_leaf_cluster_proxy_classes(classes, leaf_cluster_shadow_enabled())
		for &slot, i in slots do slot.shadow_class = classes[i]
	}

	addresses^ = Gpu_Model_Addresses {
		vertex_positions       = pos_address,
		vertex_attributes      = attr_address,
		indices                = index_address,
		vertex_wind            = wind_address,
		mesh_colliders         = meta_address + u64(off_collider),
		lod_descriptors        = meta_address + u64(off_lod),
		mesh_dequant           = meta_address + u64(off_dequant),
		meshlet_vertex_indices   = meshlet_vtx_address,
		meshlet_triangle_indices = meshlet_tri_address,
		meshlet_descriptors      = meshlet_desc_address,
		meshlet_draw_descriptors = meshlet_draw_address,
		meshlet_colliders        = meshlet_coll_address,
		node_transforms        = loader.node_address,
		mesh_instances         = instance_address,
		skin_model_index       = skin_model_index,
		wind_flags             = wind_flags,
		wind_params0 = mth.Vec4{
			d.model_wind.strength,
			d.model_wind.speed,
			d.model_wind.rolling,
			d.model_wind.amplitude,
		},
		wind_params1 = mth.Vec4{d.model_wind.droop, d.model_wind.phase, d.model_wind.stiffness, 0},
		is_ready               = queued == 0 ? 1 : 0,
		vertex_count           = total_vertices,
		index_count            = total_indices,
		average_lod_idx_count  = total_indices / max(u32(len(slots)), 1),
		mesh_count             = u32(len(slots)),
		mesh_dequant_count     = u32(len(slots)),
		global_collider = Gpu_Mesh_Collider {
			center   = center,
			radius   = math.sqrt(half[0] * half[0] + half[1] * half[1] + half[2] * half[2]),
			aabb_min = global_min,
			aabb_max = global_max,
		},
	}

	// Model / mesh allocation tables + indirect commands.
	loader_build_allocations(store, gpu, record_id, model_id, first_mesh, slots, slot_materials, index_arena_base_u32, d.mesh_instances)
	fmt.printfln("[BF_GPU] model %q registered modelId=%d meshes=%d commands=%d", record_source, model_id, len(slots), len(gpu.indirect_commands))

	Core.asset_set_refs(loader.db, record_id, nil)
	return .Ready, d.total_bytes + payload_bytes
}

// loader_commit_models drains the decoded-model lists the gather stage filled
// and commits as many as the step budget allows. A decoded model whose material
// is still loading stays in its partition list for a later retry.
@(private)
loader_commit_models :: proc(
	loader: ^Asset_Loader,
	store: ^GPU_Resource_Store,
	backend: ^GPU_Backend,
	gpu: ^GPU_Scene,
	budget: ^Loader_Budget,
) -> int {
	loaded := 0
	for p in 0 ..< GATHER_PARTITIONS {
		list := &loader.decoded_parts[p]
		for i := len(list) - 1; i >= 0; i -= 1 {
			d := list[i]
			rec := Core.asset_get(loader.db, d.record_id)
			// Drop entries whose record left the queue (ready / failed / unloaded).
			if rec == nil || (rec.state != .Queued && rec.state != .Loading) {
				ordered_remove(list, i)
				decoded_model_destroy(loader, &d)
				continue
			}
			if uint(loaded) >= uint(LOADER_MODEL_STEP_CAP) do continue
			if budget_exhausted(budget, loader.budget_bytes, loader.budget_ms) do continue

			result, size := loader_commit_model(loader, store, backend, gpu, &d)
			switch result {
			case .Ready:
				budget.bytes += size
				Core.asset_mark_ready(loader.db, d.record_id)
				ordered_remove(list, i)
				decoded_model_destroy(loader, &d)
				loaded += 1
			case .Pending:
				// Keep the decoded payload; the dependency may land next step.
			case .Failed:
				// Decode-side failures carry a message and were not reported yet;
				// commit-side failures already called loader_fail.
				if len(d.error) > 0 {
					loader_fail(loader, d.record_id, d.source, d.error)
				}
				ordered_remove(list, i)
				decoded_model_destroy(loader, &d)
			}
		}
	}
	return loaded
}

// loader_shadow_class_for_slot maps a mesh slot's material and model wind
// flags to the compact shadow caster region it renders into.
@(private)
loader_shadow_class_for_slot :: proc(material_name: string, wind_flags: u32, skinned: bool) -> u32 {
	if skinned do return SHADOW_CASTER_CLASS_ANIMATED
	// FoliageWind.glsl animates a model only with BMODEL_WIND_FLAG_MATERIAL, so
	// that bit decides whether the caster can live in the cached static layers.
	if (wind_flags & formats.BMODEL_WIND_FLAG_MATERIAL) == 0 {
		return SHADOW_CASTER_CLASS_SOLID
	}
	lower := strings.to_lower(material_name, context.temp_allocator)
	// Shadow-only leaf-cluster proxy slot ("leaves_shadow"): casts like a leaf
	// caster, but the loader hides it from the camera passes and suppresses the
	// model's full leaf slots so one card per cluster casts the leaf shadow.
	if strings.contains(lower, "shadow") {
		return SHADOW_CASTER_CLASS_LEAF | SHADOW_CASTER_CLASS_CLUSTER_PROXY
	}
	if strings.contains(lower, "frond") || strings.contains(lower, "palm") {
		return SHADOW_CASTER_CLASS_FROND
	}
	// BF_Foliage names its leaf material "leaves", which does not contain "leaf".
	if strings.contains(lower, "leaf") || strings.contains(lower, "leaves") ||
	   strings.contains(lower, "needle") || strings.contains(lower, "foliage") {
		return SHADOW_CASTER_CLASS_LEAF
	}
	// Branches, trunks, bark and roots of a wind model sway too (the trunk and
	// branch weights), so they belong in the per-frame dynamic shadow layers: as
	// a solid caster their shadow would sit in the cached static layer and stay
	// behind the swaying mesh until the next static refresh.
	return SHADOW_CASTER_CLASS_BRANCH
}

// loader_apply_leaf_cluster_proxy_classes resolves the model-wide leaf proxy
// rules once every slot has its base shadow class. With a proxy present and the
// feature enabled, the proxy casts and the full leaf slots are suppressed; with
// the A/B switch off the proxy is suppressed and the full leaves keep casting.
// Non-leaf casters (branches, trunks, roots, fronds) are never touched.
@(private)
loader_apply_leaf_cluster_proxy_classes :: proc(classes: []u32, proxy_enabled: bool) {
	proxy_index := -1
	for class, index in classes {
		if (class & SHADOW_CASTER_CLASS_CLUSTER_PROXY) != 0 {
			proxy_index = index
			break
		}
	}
	if proxy_index < 0 do return
	if !proxy_enabled {
		classes[proxy_index] = SHADOW_CASTER_CLASS_CLUSTER_PROXY | SHADOW_CASTER_CLASS_NO_CAST
		return
	}
	for &class, index in classes {
		if index == proxy_index do continue
		if (class & SHADOW_CASTER_CLASS_CLUSTER_PROXY) != 0 do continue
		if (class & SHADOW_CASTER_CLASS_LEAF) != 0 {
			class = SHADOW_CASTER_CLASS_NO_CAST
		}
	}
}

// slot_is_ready checks the compact vertex layout marker and the submesh's
// vertex range.
@(private)
slot_is_ready :: proc(slot: ^Model_Slot) -> bool {
	view := &slot.view
	// The DEQUANT section marks the compact vertex layout; without it the file
	// carries the legacy full-float records the current shader cannot decode.
	if !view.has_dequant do return false

	start := int(slot.submesh.vertex_offset)
	count := int(slot.submesh.vertex_count)
	if count <= 0 do return false
	if start + count > int(view.info.vertex_count) do return false
	return len(view.gpu_positions) >= (start + count) * size_of(Gpu_Vertex_Position) &&
	       len(view.gpu_attributes) >= (start + count) * size_of(Gpu_Vertex_Attributes)
}

// loader_alloc_payload creates one arena-routed model payload. A zero size
// returns an invalid handle with success; any other failure is reported.
@(private)
loader_alloc_payload :: proc(
	loader: ^Asset_Loader,
	backend: ^GPU_Backend,
	id: Core.Asset_ID,
	source: string,
	usage: Gpu_Buffer_Usage,
	size: int,
	failure: string,
) -> (Gpu_Buffer_Handle, bool) {
	if size <= 0 do return Gpu_Buffer_Handle(0), true
	handle := backend.create_asset_buffer(usage, u64(size), 16)
	if handle == Gpu_Buffer_Handle(0) {
		loader_fail(loader, id, source, failure)
		return Gpu_Buffer_Handle(0), false
	}
	return handle, true
}

// loader_report_arena_stats_if_settled writes one line per geometry / metadata
// arena once every model has finished streaming (peak usage and fragmentation
// explain an arena fallback).
@(private)
loader_report_arena_stats_if_settled :: proc(loader: ^Asset_Loader) {
	if loader.arena_stats_reported do return
	if loader_models_pending(loader) do return

	classes := [?]GPU_Resource_Class{.Vertex, .Index, .Mesh_Descriptor, .Node_Transform}
	used_any := false
	for class in classes {
		if gpu_arena_stats(gpu_arena_for_class(class)).used > 0 {
			used_any = true
			break
		}
	}
	if !used_any do return

	loader.arena_stats_reported = true
	for class in classes {
		stats := gpu_arena_stats(gpu_arena_for_class(class))
		if stats.capacity == 0 do continue
		fmt.printfln(
			"[BF_GPU/Arena] %v used=%d/%d peak=%d free=%d frag=%.3f suballocs=%d grows=%d",
			class,
			stats.used,
			stats.capacity,
			stats.peak_used,
			stats.free,
			stats.fragmentation,
			stats.live_suballocs,
			stats.grow_count,
		)
	}
}

// loader_models_pending reports whether a model record is still queued. Mesh
// records are ignored: their payload is owned by the parent model.
@(private)
loader_models_pending :: proc(loader: ^Asset_Loader) -> bool {
	if loader == nil || loader.db == nil do return false
	for &record in loader.db.records {
		if record.type != .Model do continue
		if record.state == .Queued || record.state == .Loading do return true
	}
	return false
}

@(private)
align_up :: proc(value: int, alignment: int) -> int {
	if alignment <= 0 do return value
	return (value + alignment - 1) / alignment * alignment
}

@(private)
loader_ensure_node_buffer :: proc(loader: ^Asset_Loader, backend: ^GPU_Backend, gpu: ^GPU_Scene) -> bool {
	if loader.node_ready do return true
	node := Gpu_Node_Transform {
		global_transform = mth.Mat4 {
			1, 0, 0, 0,
			0, 1, 0, 0,
			0, 0, 1, 0,
			0, 0, 0, 1,
		},
		global_transform_it = mth.Mat4 {
			1, 0, 0, 0,
			0, 1, 0, 0,
			0, 0, 1, 0,
			0, 0, 0, 1,
		},
	}
	handle := backend.create_asset_buffer(
		Gpu_Buffer_Usage{.Node_Transform_Data, .Storage_Buffer, .Shader_Device_Address},
		u64(size_of(Gpu_Node_Transform)),
		16,
	)
	if handle == Gpu_Buffer_Handle(0) do return false
	node_bytes := mem.ptr_to_bytes(&node)
	if !queue_asset_upload(gpu, handle, node_bytes) {
		backend.destroy_buffer(handle)
		return false
	}
	loader.node_buffer = handle
	loader.node_address = backend.get_device_address(handle)
	loader.node_ready = true
	return true
}

// -------------------------------
// Allocation tables.
// -------------------------------

// Seed size of the global instance index buffer; grows by powers of two.
// Sized for a Bistro-class map: every command reserves ASSET_INSTANCE_CAPACITY
// (32) instance slots, so ~12k commands need ~385k entries. Pre-sizing avoids
// a mid-stream resize that would invalidate the other frame slot's address.
INSTANCE_INDEX_INITIAL_CAPACITY :: 1_048_576

// loader_build_allocations appends one model allocation, four mesh-allocation
// slots per mesh, and one traditional indirect command per active (mesh, lod).
// `first_mesh` is the model's first GPU_Mesh_ID; meshes are contiguous.
@(private)
loader_build_allocations :: proc(
	store: ^GPU_Resource_Store,
	gpu: ^GPU_Scene,
	asset: Core.Asset_ID,
	model_id: GPU_Model_ID,
	first_mesh: GPU_Mesh_ID,
	slots: []Model_Slot,
	materials: []GPU_Material_ID,
	index_arena_base_u32: u32,
	instances: []Gpu_Mesh_Instance,
) {
	// Highest LOD count across the model's meshes: the GPU selector must not pick
	// a level past this, or the inactive slot silently drops the draw.
	baked_lods: u32 = 1
	for &slot in slots {
		// The converter can report four LOD slots while only LOD 0 is populated;
		// derive the bound from the LODs that actually carry indices.
		count: u32 = 0
		for lod_entry, lod in slot.lods {
			if lod >= int(ASSET_LOD_SLOTS) do break
			if lod_entry.index_count > 0 do count = u32(lod + 1)
		}
		if count == 0 do count = 1
		baked_lods = max(baked_lods, count)
	}

	// One entity expands to at most this many GPU instances on any command.
	// Different LODs can carry different socket counts, so take the max across
	// every (slot, LOD) range.
	max_instances_per_entity: u32 = 1
	for &slot in slots {
		for lod in 0 ..< ASSET_LOD_SLOTS {
			if slot.instance_counts[lod] > max_instances_per_entity {
				max_instances_per_entity = slot.instance_counts[lod]
			}
		}
	}
	model_alloc := Gpu_Model_Allocation {
		max_instances     = max(ASSET_INSTANCE_CAPACITY, max_instances_per_entity),
		mesh_alloc_offset = u32(len(gpu.mesh_allocations.data)),
		mesh_alloc_count  = u32(len(slots)) * ASSET_LOD_SLOTS,
		lod_count         = baked_lods,
		// Auto until a per-asset profile arrives from the editor.
		lod_override      = Core.ASSET_LOD_AUTO,
	}
	append(&gpu.model_allocations.data, model_alloc)
	append(&gpu.model_instance_scales, max_instances_per_entity)
	// CPU bridge mirror: only materialise the host copy when the bridge is
	// active; the GPU path reads the device buffer.
	instance_base: u32 = INVALID_INDEX
	if (gpu.cpu_visibility || BF_GPU_STATE.vulkan.ray_tracing_available) && len(instances) > 0 {
		instance_base = u32(len(gpu.cpu_mesh_instances))
		append(&gpu.cpu_mesh_instances, ..instances)
	}
	append(&gpu.model_instance_bases, instance_base)
	gpu.model_allocations.dense_used = u32(len(gpu.model_allocations.data))
	gpu_scene_mark_asset_dirty(gpu, .Global_Model_Allocation)

	// Publish the real baked level count so the editor can list exactly the
	// levels this asset has in the View LOD menu.
	asset_lod_set_levels(asset, baked_lods)

	for &slot, mesh_i in slots {
		global_mesh_id := u32(first_mesh) + u32(mesh_i)
		has_meshlets := slot.use_meshlets
		register_pipeline_lookup(gpu, global_mesh_id, has_meshlets ? 1 : 0)
		material_id := GPU_MATERIAL_INVALID
		if mesh_i < len(materials) do material_id = materials[mesh_i]
		material_dense := gpu_material_dense_index(gpu, material_id)
		register_material_lookup(gpu, global_mesh_id, material_dense)

		// Compact class the GPU draw-group table forwards to DrawCompaction:
		// static/skinned opaque single-sided (cull back) and double-sided (no
		// cull), plus one transparent region. The whole allocation shares one
		// command, so cull mode is carried here rather than per matType.
		skinned := (slot.shadow_class & SHADOW_CASTER_CLASS_ANIMATED) != 0
		material_class: u32 = skinned ? COMPACT_CLASS_OPAQUE_BACK + COMPACT_CLASS_SKINNED_OFFSET : COMPACT_CLASS_OPAQUE_BACK
		shadow_class := slot.shadow_class
		if material := gpu_material_get(store, material_id); material != nil {
			material_class = material_compact_class(material.flags, skinned)
			shadow_class = shadow_class_apply_material(shadow_class, material.flags)
		}
		if (slot.shadow_class & SHADOW_CASTER_CLASS_CLUSTER_PROXY) != 0 {
			// Shadow-only leaf-cluster proxy: no camera pass draws this slot.
			material_class = COMPACT_CLASS_SHADOW_PROXY
		}

		// Host-only mirror of the cook data the CPU bridge needs to repeat the GPU
		// LOD selection: one collider per mesh, four target errors per slot.
		collider := Gpu_Mesh_Collider{}
		runtime.mem_copy(&collider, &slot.submesh_collider, size_of(Gpu_Mesh_Collider))
		append(&gpu.mesh_colliders, collider)
		lod_errors: [ASSET_LOD_SLOTS]f32
		for l in 0 ..< ASSET_LOD_SLOTS {
			if l < int(slot.lod_count) && l < len(slot.lods) {
				lod_errors[l] = slot.lods[l].target_error
			}
		}

		running: u32 = 0
		for lod in 0 ..< ASSET_LOD_SLOTS {
			alloc := Gpu_Mesh_Allocation {
				material_class = material_class,
				shadow_class   = shadow_class,
				instance_start = slot.instance_starts[lod],
				instance_count = slot.instance_counts[lod],
			}
			// A base mesh with no socket placement on this LOD has nothing to draw;
			// skipping it keeps its command inactive so no stray instance index
			// reaches a slot.
			active := lod < int(slot.lod_count) && slot.instance_counts[lod] > 0
			if active {
				entry := Gpu_LOD_Descriptor{}
				if lod < len(slot.lods) {
					entry = Gpu_LOD_Descriptor {
						index_offset = slot.index_base + running,
						index_count  = slot.lods[lod].index_count,
					}
					running += slot.lods[lod].index_count
				}
				if entry.index_count > 0 {
					if has_meshlets {
						draw := formats.Gpu_Meshlet_Draw_Descriptor{}
						if lod < len(slot.meshlet_draws) do draw = slot.meshlet_draws[lod]
						if draw.meshlet_count > 0 {
							// One meshlet command per (mesh, lod). groupCountX is the
							// instance count the culling chain atomically appends;
							// groupCountY is the fixed cluster-block count.
							cmd_index := u32(len(gpu.meshlet_indirect_commands))
							blocks := max(u32(1), (draw.meshlet_count + 31) / 32)
							append(&gpu.meshlet_indirect_commands, GPU_Meshlet_Indirect_Command {
								group_count_x = 0,
								group_count_y = blocks,
								group_count_z = 1,
							})
							gpu_scene_mark_asset_dirty(gpu, .Global_Meshlet_Indirect_Command)

							desc_index := u32(len(gpu.meshlet_draw_descriptors))
							append(&gpu.meshlet_draw_descriptors, Gpu_Mesh_Draw_Descriptor {
								model_index      = u32(model_id),
								mesh_index       = u32(mesh_i),
								lod_index        = u32(lod),
								indirect_index   = cmd_index,
								is_meshlet_pipe  = 1,
							})
							gpu_scene_mark_asset_dirty(gpu, .Global_Meshlet_Draw_Descriptor)

							alloc.descriptor_index = desc_index
							for mat_type in 0 ..< MATERIAL_RENDER_COUNT {
								alloc.indirect_indices[PIPELINE_MESHLET][mat_type] = cmd_index
								alloc.active_types[PIPELINE_MESHLET][mat_type] = 1
							}
						}
					} else {
						indirect_index := u32(len(gpu.indirect_commands))
						// Real-index draw: the traditional pass binds the shared index
						// arena and the command's firstIndex is the model's absolute base
						// in the arena plus this LOD's offset, so the hardware fetches the
						// real vertex index (and its post-transform cache reuses vertices).
						append(&gpu.indirect_commands, GPU_Indirect_Command {
							index_count    = entry.index_count,
							instance_count = 0, // the culling reset / atomicAdd owns this
							first_index    = index_arena_base_u32 + entry.index_offset,
							vertex_offset  = 0,
							first_instance = 0,
						})
						gpu_scene_mark_asset_dirty(gpu, .Global_Indirect_Command)
						alloc.indirect_indices[0][0] = indirect_index
						alloc.active_types[0][0] = 1
						for mat_type in 1 ..< MATERIAL_RENDER_COUNT {
							alloc.indirect_indices[0][mat_type] = indirect_index
							alloc.active_types[0][mat_type] = 1
						}
						alloc.descriptor_index = register_draw_descriptor(gpu, Gpu_Mesh_Draw_Descriptor {
							model_index      = u32(model_id),
							mesh_index       = u32(mesh_i),
							lod_index        = u32(lod),
							indirect_index   = indirect_index,
							is_meshlet_pipe  = 0,
							index_base       = entry.index_offset,
						})
					}
				}
			}
			append(&gpu.mesh_allocations.data, alloc)
			gpu.mesh_allocations.dense_used = u32(len(gpu.mesh_allocations.data))
			append(&gpu.mesh_lod_errors, lod_errors)
		}
	}

	// Assign only the newly appended model's instance ranges. Re-walking every
	// prior model here made streaming N models O(N^2): Bistro's 3.4k models spent
	// seconds reassigning identical ranges. The new commands append at the scene's
	// running cursor, keeping the ranges contiguous and non-overlapping.
	model_index := len(gpu.model_allocations.data) - 1
	_ = gpu_scene_assign_instance_ranges(gpu, nil, model_index, gpu.instance_cursor)
}

// asset_loader_has_pending reports whether any asset is still queued / loading.
// Failed records are excluded (already given up for this generation).
// The answer is memoized per DB generation: the scan is O(records), so an
// idle loader must not repeat it every frame.
asset_loader_has_pending :: proc(loader: ^Asset_Loader) -> bool {
	if loader == nil || loader.db == nil do return false
	db := loader.db
	if loader.pending_cache_valid && db.generation == loader.pending_cache_generation {
		return loader.pending_cache
	}
	pending := false
	for &record in db.records {
		if record.state == .Queued || record.state == .Loading {
			pending = true
			break
		}
	}
	loader.pending_cache_valid = true
	loader.pending_cache = pending
	loader.pending_cache_generation = db.generation
	return pending
}
