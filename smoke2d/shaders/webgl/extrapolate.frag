#version 450
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_samplerless_texture_functions : require
#define SMOKE_TEXTURES
#include "smokeHeader.glsl"

// extrapolate.comp
layout(location = 0) out vec4 flow;

void main() {
    ivec2 id = ivec2(gl_FragCoord.xy);
    flow = texelFetch(flowTexture, id, 0);
    if (id.y == 0) {
        flow.x = loadField(id.x, id.y + 1, U_FIELD);
    } else if (id.y == gridResolution.y - 1) {
        flow.x = loadField(id.x, id.y - 1, U_FIELD);
    } else if (id.x == 0) {
        flow.y = loadField(id.x + 1, id.y, V_FIELD);
    } else if (id.x == gridResolution.x - 1) {
        flow.y = loadField(id.x - 1, id.y, V_FIELD);
    }
}
