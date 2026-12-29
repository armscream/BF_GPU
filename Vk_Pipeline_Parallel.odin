// BF_GPU/Vk_Pipeline_Parallel.odin
// Parallel pipeline builds sharing the single internally-synchronized
// VkPipelineCache. Blocks until all jobs finish, so descriptor arrays and
// specialization data can stay on the caller's stack.

package BF_GPU

import "core:sync"
import "core:thread"
import vk "vendor:vulkan"

// Four workers overlaps the renderer's batches without flooding the driver compiler.
PARALLEL_PIPELINE_WORKERS :: 4

@(private)
Parallel_Build_Shared :: struct {
	graphics:   []Graphics_Pipeline_Description,
	compute:    []Compute_Pipeline_Description,
	results:    []rawptr,
	next:       int,
}

@(private)
Parallel_Build_Worker :: struct {
	shared: ^Parallel_Build_Shared,
	slot:   int,
}

@(private = "file")
parallel_build_one :: proc(shared: ^Parallel_Build_Shared, i: int) -> rawptr {
	if len(shared.graphics) > 0 do return vulkan_create_graphics_pipeline(&shared.graphics[i])
	if len(shared.compute) > 0 do return vulkan_create_compute_pipeline(&shared.compute[i])
	return nil
}

@(private)
parallel_build_worker :: proc(w: Parallel_Build_Worker) {
	shared := w.shared
	if shared == nil do return
	if w.slot < 0 || w.slot >= PARALLEL_PIPELINE_WORKERS do return

	for {
		i := sync.atomic_add(&shared.next, 1)
		if i >= len(shared.results) do break
		shared.results[i] = parallel_build_one(shared, i)
	}
}

// Builds `shared.results` from whichever descriptor slice is populated.
@(private)
parallel_build_run :: proc(shared: ^Parallel_Build_Shared) {
	count := len(shared.results)
	if count == 0 do return

	workers := min(count, PARALLEL_PIPELINE_WORKERS)
	if workers <= 1 {
		for i in 0 ..< count {
			shared.results[i] = parallel_build_one(shared, i)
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

	// Thread creation failed: finish remaining jobs so the result set is complete.
	if started < workers {
		for i in 0 ..< count {
			if shared.results[i] != nil do continue
			shared.results[i] = parallel_build_one(shared, i)
		}
	}
}
