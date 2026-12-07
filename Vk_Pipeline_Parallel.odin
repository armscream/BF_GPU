// BF_GPU/Vk_Pipeline_Parallel.odin
//
// Runs a batch of independent pipeline builds across a few worker threads.
// Each worker owns a private VkPipelineCache seeded from the persisted blob, so
// vkCreate*Pipelines is never called concurrently on the same cache object.
// After the workers join their caches are merged back into the session cache.
//
// The batch call blocks until every job finishes, so the descriptor arrays (and
// their specialization data) can stay on the caller's stack.

package BF_GPU

import "core:sync"
import "core:thread"
import vk "vendor:vulkan"

// A cold pipeline compile can take a while; four workers is enough to overlap
// the batches the renderer builds without flooding the driver's compiler.
PARALLEL_PIPELINE_WORKERS :: 4

@(private)
Parallel_Build_Shared :: struct {
	graphics:   []Graphics_Pipeline_Description,
	compute:    []Compute_Pipeline_Description,
	results:    []rawptr,
	next:       int,
	caches:     [PARALLEL_PIPELINE_WORKERS]vk.PipelineCache,
	cache_data: []byte,
}

@(private)
Parallel_Build_Worker :: struct {
	shared: ^Parallel_Build_Shared,
	slot:   int,
}

@(private)
parallel_build_worker :: proc(w: Parallel_Build_Worker) {
	shared := w.shared
	if shared == nil do return
	if w.slot < 0 || w.slot >= PARALLEL_PIPELINE_WORKERS do return

	if len(shared.cache_data) > 0 {
		shared.caches[w.slot] = vulkan_pipeline_cache_create_local(shared.cache_data)
	}
	VULKAN_PIPELINE_CACHE_TLS_SET = true
	VULKAN_PIPELINE_CACHE_TLS = shared.caches[w.slot]
	defer {
		VULKAN_PIPELINE_CACHE_TLS_SET = false
		VULKAN_PIPELINE_CACHE_TLS = {}
	}

	for {
		i := sync.atomic_add(&shared.next, 1)
		if i >= len(shared.results) do break
		if len(shared.graphics) > 0 {
			shared.results[i] = vulkan_create_graphics_pipeline(&shared.graphics[i])
		} else if len(shared.compute) > 0 {
			shared.results[i] = vulkan_create_compute_pipeline(&shared.compute[i])
		}
	}
}

// parallel_build_run builds `shared.results` from whichever descriptor slice is
// populated. `cache_data` seeds each worker cache; it must stay alive for the
// duration of the call.
@(private)
parallel_build_run :: proc(shared: ^Parallel_Build_Shared) {
	count := len(shared.results)
	if count == 0 do return

	workers := min(count, PARALLEL_PIPELINE_WORKERS)
	if workers <= 1 {
		for i in 0 ..< count {
			if len(shared.graphics) > 0 {
				shared.results[i] = vulkan_create_graphics_pipeline(&shared.graphics[i])
			} else if len(shared.compute) > 0 {
				shared.results[i] = vulkan_create_compute_pipeline(&shared.compute[i])
			}
		}
		return
	}

	started := 0
	threads: [PARALLEL_PIPELINE_WORKERS]^thread.Thread
	for i in 0 ..< workers {
		threads[i] = thread.create_and_start_with_poly_data(
			Parallel_Build_Worker{shared = shared, slot = i},
			parallel_build_worker,
		)
		if threads[i] == nil do break
		started += 1
	}
	for i in 0 ..< started {
		thread.join(threads[i])
		thread.destroy(threads[i])
	}

	vulkan_pipeline_cache_merge_sources(shared.caches[:workers])

	// Thread creation failed: finish the remaining jobs here so the caller still
	// gets a complete result set.
	if started < workers {
		for i in 0 ..< count {
			if shared.results[i] != nil do continue
			if len(shared.graphics) > 0 {
				shared.results[i] = vulkan_create_graphics_pipeline(&shared.graphics[i])
			} else if len(shared.compute) > 0 {
				shared.results[i] = vulkan_create_compute_pipeline(&shared.compute[i])
			}
		}
	}
}
