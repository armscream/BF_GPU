#version 460

// Stencil mark pass for the selection outline. It writes no colour (the pipeline
// masks every channel); only the stencil / depth-stencil state applies. The
// vertex shader expands the silhouette when renderMode == 3 and draws it at its
// normal size when renderMode == 2, so the two passes bracket the outline ring.

layout(location = 6) in float inHidden;

void main() {
    if (inHidden > 0.0) discard;
}
