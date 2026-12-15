// BF_GPU/Terrain_Profile.odin
//
// Terrain budget checks for build/upload work and GPU cull survivors. The
// renderer records the same values into Renderer_Diagnostics.terrain; tests and
// CI gate on the pure sample/budget check.

package BF_GPU

Terrain_Profile_Sample :: struct {
	build_ns:        u64,
	upload_ns:       u64,
	chunks:          u32,
	cull_candidates: u32,
	cull_visible:    u32,
}

Terrain_Profile_Budget :: struct {
	max_build_ns:        u64,
	max_upload_ns:       u64,
	max_chunks:          u32,
	max_visible_ratio:   f32,
}

Terrain_Profile_Budget_Result :: struct {
	ok:           bool,
	build_over:   bool,
	upload_over:  bool,
	chunks_over:  bool,
	cull_over:    bool,
}

TERRAIN_PROFILE_DEFAULT_BUDGET :: Terrain_Profile_Budget {
	max_build_ns      = 500_000_000,
	max_upload_ns     = 64_000_000,
	max_chunks        = TERRAIN_CHUNK_CAP,
	max_visible_ratio = 1.0,
}

terrain_profile_check_budget :: proc(
	sample: Terrain_Profile_Sample,
	budget: Terrain_Profile_Budget,
) -> Terrain_Profile_Budget_Result {
	result := Terrain_Profile_Budget_Result{ok = true}
	if budget.max_build_ns > 0 && sample.build_ns > budget.max_build_ns {
		result.build_over = true
		result.ok = false
	}
	if budget.max_upload_ns > 0 && sample.upload_ns > budget.max_upload_ns {
		result.upload_over = true
		result.ok = false
	}
	if budget.max_chunks > 0 && sample.chunks > budget.max_chunks {
		result.chunks_over = true
		result.ok = false
	}
	if budget.max_visible_ratio > 0 && sample.cull_candidates > 0 {
		ratio := f32(sample.cull_visible) / f32(sample.cull_candidates)
		if ratio > budget.max_visible_ratio {
			result.cull_over = true
			result.ok = false
		}
	}
	return result
}
