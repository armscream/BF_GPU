// BF_GPU/Shaders/Passes/Morton/MortonSortSharedBody.glsl
//
// Bitonic sort body shared by the single-workgroup Morton sort variants. The
// including .comp file supplies the 64-bit / buffer-reference extensions,
// local_size_x, the MortonSortPC push-constant block and `pc`, and (for the
// warp variant) the subgroup extensions via `MORTON_SUBGROUP_SORT`.
//
// The packed word is one u64 per element (key high 32, dense index low 32), so
// a single unsigned compare keeps chunks deterministic. Shared memory holds
// the whole sort set; `barrier()` between compare-exchange distances makes it
// correct across workgroups.
//
// MORTON_SUBGROUP_SORT replaces the shared-memory compare-exchange with a
// subgroup-shuffle network for distances below the subgroup size:
//   * j >= subgroupSize: shared memory + barrier (unchanged),
//   * j <  subgroupSize: subgroupShuffleXor, no barrier.
// The host only selects this pipeline when the workgroup is a whole number of
// subgroups and `count` is a power of two >= subgroupSize, so every executing
// subgroup is fully active and pairs stay inside an aligned subgroup block.

#ifndef BF_MORTON_SORT_SHARED_BODY_GLSL
#define BF_MORTON_SORT_SHARED_BODY_GLSL

// The host sizes the shared array to the device's maxComputeSharedMemorySize
// via specialization constant 0 (8 bytes per packed key/value word). The
// default keeps the 2,048-element / 16 KiB Vulkan-guaranteed minimum.
layout(constant_id = 0) const uint MORTON_SORT_CAPACITY = 2048u;

shared uint64_t sPacked[MORTON_SORT_CAPACITY];

#ifdef MORTON_SUBGROUP_SORT
// Compare-exchange for one distance j < subgroupSize. Partner lanes live in
// the same subgroup (the host guarantees aligned, fully-active subgroups), so
// the shuffle network needs no barrier. Both lanes compute the same direction
// via `(i & k)`, matching the shared-memory path.
void subgroupCompareExchange(uint n, uint k, uint j, uint tid) {
    for (uint i = tid; i < n; i += gl_WorkGroupSize.x) {
        uint64_t mine = sPacked[i];
        uint lo = uint(mine & 0xFFFFFFFFu);
        uint hi = uint(mine >> 32);
        uint partnerLo = subgroupShuffleXor(lo, j);
        uint partnerHi = subgroupShuffleXor(hi, j);
        uint64_t partner = (uint64_t(partnerHi) << 32) | uint64_t(partnerLo);

        bool ascending = (i & k) == 0u;
        bool take = ascending ? (mine > partner) : (mine < partner);
        if (take) {
            sPacked[i] = partner;
        }
    }
}
#endif

void mortonSortBody() {
    uint n = pc.count;
    if (n > MORTON_SORT_CAPACITY) return;

    FrameGlobalContext ctx = GET_FRAME_CONTEXT(pc.frameGlobalContextBufferAddr);
    uint tid = gl_LocalInvocationID.x;
    uint stride = gl_WorkGroupSize.x;

    for (uint i = tid; i < n; i += stride) {
        sPacked[i] = GET_MORTON_PACKED(ctx.mortonKeysBufferAddr, i);
    }
    barrier();

    // Bitonic network: `k` is the merged run length, `j` the compared
    // distance inside it.
    for (uint k = 2; k <= n; k <<= 1) {
        for (uint j = k >> 1; j > 0; j >>= 1) {
#ifdef MORTON_SUBGROUP_SORT
            if (j < gl_SubgroupSize) {
                subgroupCompareExchange(n, k, j, tid);
                continue;
            }
#endif
            for (uint i = tid; i < n; i += stride) {
                uint ij = i ^ j;
                if (ij <= i) continue;

                uint64_t a = sPacked[i];
                uint64_t b = sPacked[ij];

                bool ascending = (i & k) == 0u;
                bool swap = ascending ? (a > b) : (a < b);
                if (!swap) continue;

                sPacked[i] = b;
                sPacked[ij] = a;
            }
            // Every pair is disjoint within a stage, so one barrier per
            // compare-exchange distance is enough.
            barrier();
        }
#ifdef MORTON_SUBGROUP_SORT
        // The warp tail wrote sPacked without a barrier; publish it before the
        // next `k` restarts at a cross-subgroup distance.
        barrier();
#endif
    }

    for (uint i = tid; i < n; i += stride) {
        GET_MORTON_PACKED(ctx.mortonKeysBufferAddr, i) = sPacked[i];
    }
}

#endif
