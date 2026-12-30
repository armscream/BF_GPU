#version 460

// Dedicated fragment stage for the Wireframe debug view's LINE pipelines. The
// view only ever draws flat white edges, so it does not need the material
// shading program (and skipping it avoids a driver crash triggered by the full
// Traditional.frag on no-cull LINE pipelines).

layout(location = 0) out vec4 outColor;

void main() {
    outColor = vec4(1.0);
}
