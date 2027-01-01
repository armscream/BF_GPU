#ifndef BF_GPU_INCLUDES_COMMON_MATERIAL_GLSL
#define BF_GPU_INCLUDES_COMMON_MATERIAL_GLSL

#include "../Core.glsl"

struct Material { 
    vec4 color;
    vec3 emissiveColor;
    float emissiveIntensity;
    vec2 uvScale;
    float metalness;
    float roughness;
    float aoStrength;
    uint packedFlags;
    float clearcoatFactor;
    float clearcoatRoughness;
    vec3 specularColor;
    float specularFactor;
    float ior;
    uint albedoTexture;
    uint normalTexture;
    uint metalnessTexture;
    uint roughnessTexture;
    uint metallicRoughnessTexture;
    uint emissiveTexture;
    uint ambientOcclusionTexture;
    uint opacityTexture;
    uint clearcoatTexture;
    uint clearcoatRoughnessTexture;
    uint clearcoatNormalTexture;
    uint specularTexture;
    uint specularColorTexture;
    uint videoTexture;
    	// Authored greyscale thermal mask, sampled only by the thermal overlay pass.
    	// Keeps the pre-thermal 144-byte Material layout (this slot replaces the old
    	// trailing padding word), so cached shaders stay binary compatible.
    	uint customTexture0;
    	// Linear thin-surface transmission tint; zero disables subsurface scattering.
    	vec3 subsurfaceColor;
    	float subsurfacePad;
    };

layout(buffer_reference, std430) readonly restrict buffer MaterialBuffer { Material data[]; };
layout(buffer_reference, std430) readonly restrict buffer MaterialLookupBuffer { uint data[]; };

#define INVALID_SAMPLER_INDEX 0xFF

#define GET_MATERIAL(addr, idx)         (addr).data[idx]
#define GET_MATERIAL_INDEX(addr, idx)   (addr).data[idx]

#define HAS_VALID_TEXTURE(texIdx) ((texIdx) != INVALID_INDEX)

#define UNPACK_TEXTURE_ID(packedVal)  ((packedVal) & 0x00FFFFFF)
#define UNPACK_SAMPLER_ID(packedVal)  ((packedVal) >> 24)

// Texture-array atlas packing: bit 23 marks an atlas entry, bits 0..13 hold the
// atlas slot and bits 14..21 the layer (at most 256 layers per atlas). A flat
// 2D bindless index (<= 8191) leaves bit 23 clear, so the sampler shim can pick
// the array path without a separate flag. The sampler stays in the top byte.
#define PACKED_IS_ATLAS(packedVal)     (((packedVal) & 0x00800000u) != 0u)
#define UNPACK_ATLAS_ID(packedVal)     ((packedVal) & 0x3FFFu)
#define UNPACK_LAYER_ID(packedVal)     (((packedVal) >> 14u) & 0xFFu)
#define PACK_ATLAS_LAYER(atlas, layer) (0x00800000u | (((layer) & 0xFFu) << 14u) | ((atlas) & 0x3FFFu))

// Material texture fetch. A traditional indirect command is one (model, mesh,
// lod) slot, so every fragment in a draw resolves the same material; the index
// is therefore dynamically uniform. It is still written with `nonuniformEXT`
// because the qualifier is what the validator can verify, and the driver bills
// the same either way on the reference iGPU (measured A/B: identical frame
// time). If a draw ever mixes materials, this must be restructured rather than
// silently qualified.
#define SAMPLE_MATERIAL_TEXTURE(packedVal, uv) sample_material_texture((packedVal), (uv))
// Explicit LOD variant for passes that have no screen-space derivatives (shadow
// alpha test) or pick a coarser coverage mip on purpose.
#define SAMPLE_MATERIAL_TEXTURE_LOD(packedVal, uv, lod) sample_material_texture_lod((packedVal), (uv), (lod))

// A plain `?:` would let the compiler evaluate both texture fetches; an if
// keeps the branch explicit. Every fragment in a draw resolves the same
// material, so the branch is uniformly taken.
vec4 sample_material_texture(uint packedVal, vec2 uv) {
    uint samplerIndex = UNPACK_SAMPLER_ID(packedVal);
    if (PACKED_IS_ATLAS(packedVal)) {
        return texture(
            sampler2DArray(
                bfTextureArrays[nonuniformEXT(UNPACK_ATLAS_ID(packedVal))],
                bfSamplers[nonuniformEXT(samplerIndex)]),
            vec3(uv, float(UNPACK_LAYER_ID(packedVal))));
    }
    return texture(
        sampler2D(
            bfTextures[nonuniformEXT(packedVal & 0x00FFFFFFu)],
            bfSamplers[nonuniformEXT(samplerIndex)]),
        uv);
}

vec4 sample_material_texture_lod(uint packedVal, vec2 uv, float lod) {
    uint samplerIndex = UNPACK_SAMPLER_ID(packedVal);
    if (PACKED_IS_ATLAS(packedVal)) {
        return textureLod(
            sampler2DArray(
                bfTextureArrays[nonuniformEXT(UNPACK_ATLAS_ID(packedVal))],
                bfSamplers[nonuniformEXT(samplerIndex)]),
            vec3(uv, float(UNPACK_LAYER_ID(packedVal))),
            lod);
    }
    return textureLod(
        sampler2D(
            bfTextures[nonuniformEXT(packedVal & 0x00FFFFFFu)],
            bfSamplers[nonuniformEXT(samplerIndex)]),
        uv,
        lod);
}

#define IS_DOUBLE_SIDED(mat)    HAS_FLAG((mat).packedFlags, 0)
#define IS_TRANSPARENT(mat)     HAS_FLAG((mat).packedFlags, 1)
#define IS_ALPHA_TESTED(mat)    HAS_FLAG((mat).packedFlags, 2)
// Opt-in per material: use per-sample alpha-to-coverage under MSAA instead of
// the hard 0.5 discard. Only takes effect when the geometry pass is
// multisampled; the opaque pipeline enables A2C unconditionally, but a
// non-opted material writes alpha 1.0 so coverage is unaffected.
#define IS_ALPHA_TO_COVERAGE(mat) HAS_FLAG((mat).packedFlags, 3)

#define HAS_ALBEDO_TEX(mat)             HAS_VALID_TEXTURE((mat).albedoTexture)
#define HAS_NORMAL_TEX(mat)             HAS_VALID_TEXTURE((mat).normalTexture)
#define HAS_METALNESS_TEX(mat)          HAS_VALID_TEXTURE((mat).metalnessTexture)
#define HAS_ROUGHNESS_TEX(mat)          HAS_VALID_TEXTURE((mat).roughnessTexture)
#define HAS_METALLIC_ROUGHNESS_TEX(mat) HAS_VALID_TEXTURE((mat).metallicRoughnessTexture)
#define HAS_EMISSIVE_TEX(mat)           HAS_VALID_TEXTURE((mat).emissiveTexture)
#define HAS_AO_TEX(mat)                 HAS_VALID_TEXTURE((mat).ambientOcclusionTexture)
#define HAS_OPACITY_TEX(mat)            HAS_VALID_TEXTURE((mat).opacityTexture)

#define HAS_CLEARCOAT_TEX(mat)          HAS_VALID_TEXTURE((mat).clearcoatTexture)
#define HAS_CLEARCOAT_ROUGHNESS_TEX(mat) HAS_VALID_TEXTURE((mat).clearcoatRoughnessTexture)
#define HAS_CLEARCOAT_NORMAL_TEX(mat)   HAS_VALID_TEXTURE((mat).clearcoatNormalTexture)
#define HAS_SPECULAR_TEX(mat)           HAS_VALID_TEXTURE((mat).specularTexture)
#define HAS_SPECULAR_COLOR_TEX(mat)     HAS_VALID_TEXTURE((mat).specularColorTexture)
#define HAS_VIDEO_TEX(mat)              HAS_VALID_TEXTURE((mat).videoTexture)
#define HAS_CUSTOM_TEXTURE_0(mat)       HAS_VALID_TEXTURE((mat).customTexture0)

#endif