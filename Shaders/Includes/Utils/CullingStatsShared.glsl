#ifndef BF_GPU_INCLUDES_UTILS_CULLING_STATS_SHARED_GLSL
#define BF_GPU_INCLUDES_UTILS_CULLING_STATS_SHARED_GLSL

// Opt-in workgroup-local staging for the culling counters.
//
// Include this after Common/Culling.glsl (it overrides CULLING_STAT_ADD and
// needs CULLING_STAT_COUNT / CullingStatsBuffer). The shader must put its body
// in a helper called from main, then reset before and flush after it:
//
//     void main() {
//         FrameGlobalContext ctx = GET_FRAME_CONTEXT(...);
//         bf_cull_stats_reset();
//         bf_cull_body(ctx);
//         bf_cull_stats_flush(ctx.cullingStatsBufferAddr);
//     }
//
// Keeping the body in a helper means an early `return` lands back in main, so
// every invocation still reaches the barriers. That is what makes the shared
// atomics safe here: the geometry kernels bail out on boundary checks and
// frustum/occlusion rejects at different rates within one workgroup.

shared uint bfCullStats[CULLING_STAT_COUNT];

#undef CULLING_STAT_ADD
#define CULLING_STAT_ADD(addr, idx) \
    if (BF_BUFFER_PRESENT(addr)) { atomicAdd(bfCullStats[(idx)], 1u); }

void bf_cull_stats_reset() {
    if (gl_LocalInvocationIndex == 0u) {
        for (uint i = 0u; i < CULLING_STAT_COUNT; ++i) bfCullStats[i] = 0u;
    }
    barrier();
}

void bf_cull_stats_flush(CullingStatsBuffer addr) {
    barrier();
    if (gl_LocalInvocationIndex == 0u && BF_BUFFER_PRESENT(addr)) {
        for (uint i = 0u; i < CULLING_STAT_COUNT; ++i) {
            uint value = bfCullStats[i];
            if (value != 0u) atomicAdd((addr).data[i], value);
        }
    }
}

#endif
