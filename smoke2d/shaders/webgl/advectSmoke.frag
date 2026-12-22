#version 450
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_samplerless_texture_functions : require
#define SMOKE_TEXTURES
#include "smokeHeader.glsl"
#include "advect.glsl"

// advectSmoke.comp
layout(location = 0) out vec4 smoke;

void main() {
    ivec2 id = ivec2(gl_FragCoord.xy);
    smoke = vec4(advectedSmoke(id));
}
