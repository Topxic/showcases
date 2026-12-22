#version 450
#extension GL_GOOGLE_include_directive : require
#include "view.glsl"

// The plane z = 0 as a large square that stays under the camera; the lines are drawn per pixel
// from the position in space, so they do not move with it.
layout(location = 0) out vec3 vWorld;

void main() {
    int i = gl_VertexIndex < 3 ? gl_VertexIndex : (gl_VertexIndex == 3 ? 2 : (gl_VertexIndex == 4 ? 1 : 3));
    vec2 corner = vec2(i == 1 || i == 3 ? 1.0 : -1.0, i >= 2 ? 1.0 : -1.0);
    vWorld = vec3(view.eye.xy + corner * (8.0 * view.eye.w + 4.0 * abs(view.eye.z)), 0.0);
    gl_Position = view.viewProjection * vec4(vWorld, 1.0);
}
