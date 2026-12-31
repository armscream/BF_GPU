#version 460

// Depth-only fragment for the opaque solid shadow variant. The vertex path
// already discarded hidden/degenerate geometry; no material/alpha work remains.
layout(location = 5) in flat uint inLodFade;

void main() {
    // Same single-side camera-LOD crossfade choice as Shadow.frag so solid
    // casters do not cast both LODs as a double-density union.
    uint lodThreshold = inLodFade & 0xFFu;
    if (lodThreshold != 0u) {
        bool coarse = (inLodFade & (1u << 31u)) != 0u;
        if (coarse != (lodThreshold >= 128u)) discard;
    }
}
