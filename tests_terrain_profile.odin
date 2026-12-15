// Pins the terrain profiling budget checks and measures a real CPU clipmap build
// against the default budget so CI catches pathological build-time regressions.

package BF_GPU

import "core:sync"
import "core:testing"
import "core:time"

@(test)
terrain_profile_budget_flags_overruns :: proc(t: ^testing.T) {
	sample := Terrain_Profile_Sample{
		build_ns        = 100,
		upload_ns       = 50,
		chunks          = 120,
		cull_candidates = 100,
		cull_visible    = 25,
	}
	budget := Terrain_Profile_Budget{
		max_build_ns      = 200,
		max_upload_ns     = 100,
		max_chunks        = 128,
		max_visible_ratio = 0.5,
	}
	ok_result := terrain_profile_check_budget(sample, budget)
	testing.expect(t, ok_result.ok)
	testing.expect(t, !ok_result.build_over && !ok_result.upload_over && !ok_result.chunks_over && !ok_result.cull_over)

	over := sample
	over.build_ns = 201
	over.upload_ns = 101
	over.chunks = 129
	over.cull_visible = 75
	over_result := terrain_profile_check_budget(over, budget)
	testing.expect(t, !over_result.ok)
	testing.expect(t, over_result.build_over)
	testing.expect(t, over_result.upload_over)
	testing.expect(t, over_result.chunks_over)
	testing.expect(t, over_result.cull_over)

	// Zero budgets disable the corresponding check.
	disabled := terrain_profile_check_budget(over, Terrain_Profile_Budget{})
	testing.expect(t, disabled.ok)
}

@(test)
terrain_profile_cpu_build_fits_default_budget :: proc(t: ^testing.T) {
	sync.mutex_lock(&TEST_TERRAIN_PAGING_MUTEX)
	defer sync.mutex_unlock(&TEST_TERRAIN_PAGING_MUTEX)
	defer terrain_mesh_clear()

	cells := u32(1024)
	desc, heights := testclip_desc(cells, 1, testclip_flat)
	defer delete(heights)
	testing.expect(t, terrain_mesh_set(&desc), "terrain staged")

	start := time.tick_now()
	terrain_clip_update_at(0, 512, 512, 0)
	build_ns_i64 := time.duration_nanoseconds(time.tick_since(start))

	sync.mutex_lock(&TERRAIN_MESHES[0].lock)
	clip := &TERRAIN_MESHES[0].clip
	testing.expect(t, clip.valid)
	chunk_count := clip.chunk_count
	build_generation := clip.build_generation
	sync.mutex_unlock(&TERRAIN_MESHES[0].lock)
	testing.expect(t, chunk_count > 0)
	testing.expect(t, build_generation > 0)

	sample := Terrain_Profile_Sample{
		build_ns        = u64(build_ns_i64 > 0 ? build_ns_i64 : 0),
		upload_ns       = 0,
		chunks          = chunk_count,
		cull_candidates = chunk_count,
		cull_visible    = chunk_count / 2,
	}
	result := terrain_profile_check_budget(sample, TERRAIN_PROFILE_DEFAULT_BUDGET)
	testing.expectf(
		t, result.ok,
		"terrain build over budget: build=%dns chunks=%d",
		sample.build_ns, sample.chunks,
	)
}
