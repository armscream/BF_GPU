#ifndef BF_GPU_INCLUDES_CORE_GLSL
#define BF_GPU_INCLUDES_CORE_GLSL

#ifndef __cplusplus
    #extension GL_EXT_buffer_reference2 : require
    #extension GL_EXT_buffer_reference_uvec2 : require
    #extension GL_EXT_shader_8bit_storage : require
    #extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
    #extension GL_ARB_shader_draw_parameters : require
    #extension GL_EXT_nonuniform_qualifier : require
    #extension GL_GOOGLE_include_directive : require

    #define PI 3.14159265359
    #define INV_PI 0.31830988618379067154
    #define EPSILON 1e-5
    #define INVALID_INDEX 0xFFFFFFFFu

    #define SATURATE(x) clamp(x, 0.0, 1.0)

    #define HAS_FLAG(value, flagBit) (((value) & (1u << (flagBit))) != 0u)
    #define SET_FLAG(value, flagBit)   ((value) |= (1u << (flagBit)))
    #define CLEAR_FLAG(value, flagBit) ((value) &= ~(1u << (flagBit)))
    #define TOGGLE_FLAG(value, flagBit) ((value) ^= (1u << (flagBit)))
    #define SET_BIT_TO(value, bit, condition) ((condition) ? ((value) | (1u << (bit))) : ((value) & ~(1u << (bit))))

    #define PACK_UINT16(x, y)       (((x) & 0xFFFFu) | (((y) & 0xFFFFu) << 16u))
    #define UNPACK_UINT16_X(packed) ((packed) & 0xFFFFu)
    #define UNPACK_UINT16_Y(packed) (((packed) >> 16u) & 0xFFFFu)

    #define NDC_TO_UV(ndc) ((ndc) * 0.5 + 0.5)

    // Set 1: bindless resource arrays. textures are texture2D; cubes are
    // textureCube (the descriptor view must be a cube view). Material textures
    // live in texture2DArray atlases. The sampler array is the last binding so
    // it can carry a variable descriptor count.
    layout(set = 1, binding = 3) uniform texture2D bfTextures[];
    layout(set = 1, binding = 4) uniform textureCube bfCubeTextures[];
    layout(set = 1, binding = 5) uniform texture2DArray bfTextureArrays[];
    layout(set = 1, binding = 6) uniform sampler bfSamplers[];

    layout(buffer_reference, std430) readonly buffer SparseMapBuffer { 
        uint data[]; 
    };

    #define GET_SPARSE_INDEX(addr, entityId) (addr).data[entityId]
    #define HAS_COMPONENT(addr, entityId) ((addr).data[entityId] != INVALID_INDEX)

    // Optional buffer references are 0 when the host skipped the allocation.
    // glslang does not implement GL_EXT_null_pointer, so the pointer cannot be
    // compared to null directly. GL_EXT_buffer_reference_uvec2 reinterprets the
    // 64-bit address as two 32-bit words, which tests the value without pulling
    // in the Int64 capability that UHD-class iGPUs do not expose.
    bool bf_buffer_present(uvec2 addr) { return any(notEqual(addr, uvec2(0u))); }
    #define BF_BUFFER_PRESENT(ref) bf_buffer_present(uvec2(ref))
#endif

#endif