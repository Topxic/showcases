#version 450
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_samplerless_texture_functions : require
#define SMOKE_TEXTURES
#include "smokeHeader.glsl"
#include "advect.glsl"

// advectVelocities.comp
layout(location = 0) out vec4 flow;

void main() {
    ivec2 id = ivec2(gl_FragCoord.xy);
    flow = vec4(advectedVelocity(id), texelFetch(flowTexture, id, 0).zw);
}
