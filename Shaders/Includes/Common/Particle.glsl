#ifndef BF_GPU_COMMON_PARTICLE_GLSL
#define BF_GPU_COMMON_PARTICLE_GLSL

#include "../Core.glsl"

// GPU particle data shared by the simulation and the billboard draw. Every
// struct mirrors the host layout in Gpu_Types.odin byte for byte (std430).

struct GpuParticleEmitter {
    // xyz: world position. w: initial speed.
    vec4 positionSpeed;
    // x: spawn rate (particles/second). y: lifetime (seconds).
    // z: emission cone half-angle (radians). w: base size (metres).
    vec4 params;
    // rgb: linear colour. a: base alpha.
    vec4 colour;
    // xyz: gravity. w: linear drag.
    vec4 gravityDrag;
    // x/y: seed low/high. z: authored max particles. w: blend | atlas << 8.
    uvec4 misc;
};

struct GpuParticleInstance {
    // xyz: world position. w: size.
    vec4 positionSize;
    // rgb: linear colour. a: alpha after the age fade.
    vec4 colour;
    // xy: uv min. zw: uv max.
    vec4 uv;
};

struct ParticleDrawCommand {
    uint vertexCount;
    uint instanceCount;
    uint firstVertex;
    uint firstInstance;
};

layout(buffer_reference, std430) readonly buffer ParticleEmitterPool {
    GpuParticleEmitter data[];
};

layout(buffer_reference, std430) buffer ParticleInstanceBuffer {
    GpuParticleInstance data[];
};

layout(buffer_reference, std430) buffer ParticleIndirectBuffer {
    ParticleDrawCommand data[];
};

#define PARTICLE_BUCKET_ADDITIVE 0u
#define PARTICLE_BUCKET_ALPHA    1u
#define PARTICLE_BUCKET_COUNT    2u

#define PARTICLE_BLEND_MASK      0x000000FFu
#define PARTICLE_ATLAS_SHIFT     8u

#endif
