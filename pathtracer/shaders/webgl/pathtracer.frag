#version 450
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_samplerless_texture_functions : require
#define PT_TEXTURES
#include "common.glsl"
#include "tracer.glsl"

// pathtracer.comp for WebGL 2: reads the previous accumulation image and writes the next one. All
// pixels outside the current tile are copied.
layout(location = 0) out vec4 pixel;

void main() {
    ivec2 id = ivec2(gl_FragCoord.xy);
    uint cycle;
    ivec2 inTile = id - currentTile(cycle);
    pixel = loadPixel(id);
    if (all(greaterThanEqual(inTile, ivec2(0))) && all(lessThan(inTile, ivec2(1 << tileSizeExponent)))) {
        pixel = accumulate(pixel, samplePixel(id, cycle));
    }
}
