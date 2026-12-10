// BF_GPU/Asset_Pack_Simd.odin
//
// SIMD helpers for the model packing pass. The vertex/attribute payloads are
// copied with runtime.mem_copy (already vectorized); the remaining per-element
// loops are the mesh-slot stamp and the 32-bit index rebase, both widened here.

package BF_GPU

import "base:runtime"
import "core:simd"

// stamp_vertex_slot rewrites the low 16 bits of the second packed word of each
// Gpu_Vertex_Position to `slot`, preserving the first word and the high 16 bits
// of the second. The vertex is two u32, so the words to touch are the odd lanes
// of the raw stream; this mirrors the scalar
// `packed[1] = (packed[1] & 0xFFFF0000) | (slot & 0xFFFF)` exactly.
stamp_vertex_slot :: proc(dst: [^]u32, vertex_count: int, slot: u32) {
	keep := simd.u32x8 {
		0xFFFFFFFF, 0xFFFF0000, 0xFFFFFFFF, 0xFFFF0000,
		0xFFFFFFFF, 0xFFFF0000, 0xFFFFFFFF, 0xFFFF0000,
	}
	s := slot & 0xFFFF
	orv := simd.u32x8{0, s, 0, s, 0, s, 0, s}

	i := 0
	for ; i + 4 <= vertex_count; i += 4 {
		lo := i * 2
		buf: [8]u32
		runtime.mem_copy(raw_data(buf[:]), raw_data(dst[lo:lo + 8]), size_of(buf))
		v := (simd.from_array(buf) & keep) | orv
		res := simd.to_array(v)
		runtime.mem_copy(raw_data(dst[lo:lo + 8]), raw_data(res[:]), size_of(res))
	}
	for ; i < vertex_count; i += 1 {
		w := i * 2 + 1
		dst[w] = (dst[w] & 0xFFFF0000) | s
	}
}

// widen_rebase_u32 copies `count` u32 indices from `src` to `dst`, adding the
// two's-complement `delta` and mapping out-of-range results to 0. This matches
// the scalar `dst[i] = u32(i64(src[i]) + delta); idx < limit ? idx : 0` exactly:
// the modular add is the same truncation, and the u32 compare is the same test.
// Large cooked meshes (Bistro) use U32 indices, so this is the common path.
widen_rebase_u32 :: proc(src: [^]u32, dst: [^]u32, count: int, delta: u32, limit: u32) {
	dvec := simd.u32x8{delta, delta, delta, delta, delta, delta, delta, delta}
	lvec := simd.u32x8{limit, limit, limit, limit, limit, limit, limit, limit}
	zero := simd.u32x8{0, 0, 0, 0, 0, 0, 0, 0}

	i := 0
	for ; i + 8 <= count; i += 8 {
		buf: [8]u32
		runtime.mem_copy(raw_data(buf[:]), raw_data(src[i:i + 8]), size_of(buf))
		sum := simd.from_array(buf) + dvec
		mask := simd.lanes_lt(sum, lvec)
		out := simd.select(mask, sum, zero)
		res := simd.to_array(out)
		runtime.mem_copy(raw_data(dst[i:i + 8]), raw_data(res[:]), size_of(res))
	}
	for ; i < count; i += 1 {
		idx := src[i] + delta
		dst[i] = idx < limit ? idx : 0
	}
}
