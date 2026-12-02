// BF_GPU/Shaders/Includes/Common/MortonPacked.glsl
//
// Packed Morton key/value accessors. The sort stores one 64-bit word per
// element: key in the high 32 bits, dense transform index in the low 32. A
// single unsigned 64-bit compare therefore orders by key and, for equal keys,
// by dense index - the deterministic tie-break the chunk builder relies on.
//
// Only the Morton shaders include this; they already enable
// GL_EXT_shader_explicit_arithmetic_types_int64. Keeping it out of
// StaticChunk.glsl avoids forcing the 64-bit extension on every culling
// shader that only needs the chunk types.

#ifndef BF_MORTON_PACKED_GLSL
#define BF_MORTON_PACKED_GLSL

layout(buffer_reference, std430) restrict buffer MortonPackedBuffer {
    uint64_t data[];
};

#define GET_MORTON_PACKED(addr, idx)   MortonPackedBuffer(addr).data[idx]
#define MORTON_PACK(key, value)        ((uint64_t(key) << 32) | uint64_t(value))
#define MORTON_PACKED_KEY(p)           uint((p) >> 32)
#define MORTON_PACKED_VALUE(p)         uint((p) & 0xFFFFFFFFu)

#endif
