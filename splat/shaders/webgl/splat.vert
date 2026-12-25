#version 450
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_samplerless_texture_functions : require
#include "view.glsl"
#include "project.glsl"

// Without compute shaders and storage buffers: the Gaussians, already unpacked, come from a texture, and their order
// from the CPU. The view-dependent part of the colour is left out.
layout(set = 0, binding = 1) uniform texture2D splats; // 4 texels each, see Viewer.h
layout(location = 0) in float inIndex;

layout(location = 0) out vec2 vCorner;
layout(location = 1) out vec4 vColor;

void main() {
    int i = int(inIndex);
    int width = textureSize(splats, 0).x / 4;
    ivec2 at = ivec2(4 * (i % width), i / width);
    vec4 a = texelFetch(splats, at, 0);
    vec4 b = texelFetch(splats, at + ivec2(1, 0), 0);
    vec4 c = texelFetch(splats, at + ivec2(2, 0), 0);
    vColor = texelFetch(splats, at + ivec2(3, 0), 0);
    vCorner = cornerOf(gl_VertexIndex, vColor.a);
    Ellipse e = project(a.xyz, view.depth.z * mat3(vec3(a.w, b.xy), vec3(b.zw, c.x), c.yzw), vColor.a);
    vec2 offset = vCorner.x * e.axes[0] + vCorner.y * e.axes[1];
    gl_Position = e.depth == 0.0 ? vec4(0.0, 0.0, 2.0, 1.0) // not in the picture
                                 : vec4(e.centre + 2.0 * offset / view.screen.xy, 0.5, 1.0);
}
