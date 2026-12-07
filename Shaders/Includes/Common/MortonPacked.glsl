// BF_GPU/Shaders/Includes/Common/MortonPacked.glsl
//
// Packed Morton key/value accessors. Each element is stored as a uvec2
// (key, dense transform index) rather than a uint64_t so the shaders stay
// valid on devices without shaderInt64; a lexicographic compare gives the same
// ordering as the single 64-bit compare it replaces, and the key compare
// short-circuits before touching the index.
//
// Only the Morton shaders include this.

#ifndef BF_MORTON_PACKED_GLSL
#define BF_MORTON_PACKED_GLSL

layout(buffer_reference, std430) restrict buffer MortonPackedBuffer {
    uvec2 data[];
};

#define GET_MORTON_PACKED(addr, idx)   (addr).data[idx]
#define MORTON_PACK(key, value)        uvec2((key), (value))
#define MORTON_PACKED_KEY(p)           ((p).x)
#define MORTON_PACKED_VALUE(p)         ((p).y)

// Ascending order: key first, dense index as the deterministic tie-break.
bool MortonLess(uvec2 a, uvec2 b) {
    return a.x != b.x ? (a.x < b.x) : (a.y < b.y);
}

#endif
