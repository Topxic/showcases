#version 450
#extension GL_GOOGLE_include_directive : require
#include "view.glsl"
#include "project.glsl"

layout(std430, set = 0, binding = 1) readonly buffer Ellipses { uvec4 ellipses[]; };
layout(std430, set = 0, binding = 2) readonly buffer Shown { uint shown[]; };
layout(std430, set = 0, binding = 3) readonly buffer Order { uint order[]; };

layout(location = 0) out vec2 vCorner; // in standard deviations
layout(location = 1) out vec4 vColor;

void main() {
    uint i = order[gl_InstanceIndex];
    uvec4 e = ellipses[i];
    vColor = unpackUnorm4x8(shown[i]);
    vCorner = cornerOf(gl_VertexIndex, vColor.a);
    vec2 offset = vCorner.x * unpackHalf2x16(e.z) + vCorner.y * unpackHalf2x16(e.w);
    gl_Position = vColor.a == 0.0 ? vec4(0.0, 0.0, 2.0, 1.0) // not in the picture
                                  : vec4(uintBitsToFloat(e.xy) + 2.0 * offset / view.screen.xy, 0.5, 1.0);
}
