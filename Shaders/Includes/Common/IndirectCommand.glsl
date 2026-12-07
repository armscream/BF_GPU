#ifndef BF_GPU_INCLUDES_COMMON_INDIRECT_COMMAND_GLSL
#define BF_GPU_INCLUDES_COMMON_INDIRECT_COMMAND_GLSL

#include "../Core.glsl"

// ---------------------------------------------------------------------------
// Indirect command structs.
//
// The Bifrost renderer drives traditional geometry with
// vkCmdDrawIndexedIndirect, which consumes VkDrawIndexedIndirectCommand
// (5 u32 = 20 bytes). The host-side mirror in BF_GPU/Gpu_Types.odin
// (GPU_Indirect_Command) matches that layout, and the matching buffer
// stride is 20 bytes per slot (see vulkan_buffer_layout_kind).
//
// The meshlet pipeline drives its task+mesh dispatch with
// vkCmdDrawMeshTasksIndirectEXT, which consumes VkDrawMeshTasksIndirectCommandEXT
// (3 u32 = 12 bytes). The meshlet region of the global indirect command
// buffer sits immediately after the four traditional buckets
// (globalTraditionalCommandsCount * 20 bytes offset) and is read as a
// VkDrawMeshTasksIndirectBuffer with a 12-byte stride.
//
// VK_DRAW_INDEXED_CMD_STRIDE_BYTES and VK_DRAW_MESH_TASKS_CMD_STRIDE_BYTES
// are pinned to the host-side sizes so any future host-side drift shows
// up as a compile-time mismatch in tests.
//
// VK_GLOBAL_TRADITIONAL_CMD_STRIDE_BYTES / VK_GLOBAL_MESHLET_CMD_STRIDE_BYTES
// duplicate the per-region strides in a single identifier so the reset
// and culling shaders can name the regions uniformly without dragging
// in the host-side constants through more #defines.
// ---------------------------------------------------------------------------

#define VK_DRAW_INDEXED_CMD_STRIDE_BYTES      20u
#define VK_DRAW_MESH_TASKS_CMD_STRIDE_BYTES   12u
#define VK_GLOBAL_TRADITIONAL_CMD_STRIDE_BYTES 20u
#define VK_GLOBAL_MESHLET_CMD_STRIDE_BYTES     12u

struct VkDispatchIndirectCommand {
    uint groupCountX;
    uint groupCountY;
    uint groupCountZ;
};

struct VkDrawIndirectCommand {
    uint vertexCount;
    uint instanceCount;
    uint firstVertex;
    uint firstInstance;
};

struct VkDrawIndexedIndirectCommand {
    uint indexCount;
    uint instanceCount;
    uint firstIndex;
    int  vertexOffset;
    uint firstInstance;
};

struct VkDrawMeshTasksIndirectCommandEXT {
    uint groupCountX;
    uint groupCountY;
    uint groupCountZ;
};

layout(buffer_reference, std430) restrict buffer VkDispatchIndirectBuffer         { VkDispatchIndirectCommand data; };
layout(buffer_reference, std430) restrict buffer VkDrawIndirectBuffer             { VkDrawIndirectCommand data[]; };
layout(buffer_reference, std430) restrict buffer VkDrawIndexedIndirectBuffer      { VkDrawIndexedIndirectCommand data[]; };
layout(buffer_reference, std430) restrict buffer VkDrawMeshTasksIndirectBuffer     { VkDrawMeshTasksIndirectCommandEXT data[]; };

#define GET_VK_DISPATCH_CMD(addr)              (addr).data
#define GET_VK_DRAW_CMD(addr, idx)             (addr).data[idx]
#define GET_VK_DRAW_INDEXED_CMD(addr, idx)     (addr).data[idx]
#define GET_VK_MESH_TASKS_CMD(addr, idx)       (addr).data[idx]

// The global indirect command buffer holds a traditional region (20-byte
// VkDrawIndexedIndirectCommand slots) followed by a meshlet region (12-byte
// VkDrawMeshTasksIndirectCommandEXT slots). The two element sizes are not
// commensurate, so both regions are addressed as raw u32 slots: this keeps the
// math in 32 bits and needs no pointer arithmetic.
layout(buffer_reference, std430) restrict buffer GlobalIndirectCommandBuffer {
    uint data[];
};

#define GLOBAL_TRADITIONAL_U32_STRIDE 5u
#define GLOBAL_MESHLET_U32_STRIDE     3u

uint global_traditional_u32_base(uint traditionalIndex) {
    return traditionalIndex * GLOBAL_TRADITIONAL_U32_STRIDE;
}

uint global_meshlet_u32_base(uint traditionalCount, uint meshletIndex) {
    return traditionalCount * GLOBAL_TRADITIONAL_U32_STRIDE +
        meshletIndex * GLOBAL_MESHLET_U32_STRIDE;
}

#define GET_GLOBAL_TRADITIONAL_INSTANCE_COUNT(buf, index) \
    ((buf).data[global_traditional_u32_base(index) + 1u])

#define GET_GLOBAL_MESHLET_GROUP_COUNT_X(buf, traditionalCount, index) \
    ((buf).data[global_meshlet_u32_base((traditionalCount), (index))])

VkDrawIndexedIndirectCommand global_read_traditional_cmd(GlobalIndirectCommandBuffer buf, uint index) {
    uint b = global_traditional_u32_base(index);
    return VkDrawIndexedIndirectCommand(
        buf.data[b + 0u], buf.data[b + 1u], buf.data[b + 2u],
        int(buf.data[b + 3u]), buf.data[b + 4u]);
}

// ---------------------------------------------------------------------------
// Indirect draw count (prompt 05).
//
// .Global_Draw_Count is a single u32 holding the GPU-side
// indirect-count value the indirect-count draw commands
// (vkCmdDrawIndexedIndirectCount, vkCmdDrawMeshTasksIndirectCountEXT)
// read. The culling reset pass clears it to 0 at frame start; the
// culling pass then atomicAdd's into it for every (bucket) draw it
// writes, so when the draw command runs it observes the actual
// compacted draw count without CPU readback.
//
// GET_DISPATCH_DRAW_COUNT returns a writable scalar reference. The
// single thread that performs the reset (id == 0) writes 0; the
// culling chain atomicAdd's from 0. We deliberately allow direct
// indexing on the slot rather than going through `data[]` to keep
// the shader code path minimal.
// ---------------------------------------------------------------------------

layout(buffer_reference, std430) restrict buffer VkDrawCountBuffer { uint count; };

#define GET_DISPATCH_DRAW_COUNT(addr)          (addr).count

// Per-material-class counters live in one buffer (opaque at 0, transparent at
// 1). Indexing the array form avoids 64-bit pointer arithmetic.
layout(buffer_reference, std430) restrict buffer VkDrawCountArrayBuffer { uint counts[]; };

#define GET_DISPATCH_DRAW_COUNT_AT(addr, idx)  (addr).counts[idx]

// Compact draw-descriptor index list (Stage 4). Entry gl_DrawID names the
// draw-descriptor index the compaction pass emitted for that draw, so the
// vertex shader can resolve its descriptor after compaction reordered the
// candidate command list.
layout(buffer_reference, std430) restrict buffer CompactDescriptorIndexBuffer { uint data[]; };

#define GET_COMPACT_DESCRIPTOR_INDEX(addr, idx) (addr).data[idx]

#endif