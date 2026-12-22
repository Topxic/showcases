#version 450
#extension GL_GOOGLE_include_directive : require
#include "view.glsl"

// One orb, a glowing point for one or many words: a square that faces the camera, see orb.frag.
layout(location = 0) in vec4 inPlace;    // xyz: position, w: radius of the core in pixels
layout(location = 1) in vec4 inLight;    // rgb: colour, a: emittance, 0 to 1
layout(location = 2) in float inOpacity;

layout(location = 0) out vec2 vCorner; // in core radii
layout(location = 1) out vec4 vLight;
layout(location = 2) out float vOpacity;
layout(location = 3) out float vRadius;

void main() {
    // Two triangles from the vertex number: 0 1 2, 2 1 3.
    int i = gl_VertexIndex < 3 ? gl_VertexIndex : (gl_VertexIndex == 3 ? 2 : (gl_VertexIndex == 4 ? 1 : 3));
    // The glow reaches this far; the brighter the orb, the wider.
    float reach = mix(3.0, 7.0, inLight.a);
    vCorner = reach * vec2(i == 1 || i == 3 ? 1.0 : -1.0, i >= 2 ? 1.0 : -1.0);
    vLight = inLight;
    vOpacity = inOpacity;
    vRadius = inPlace.w;
    vec4 middle = view.viewProjection * vec4(inPlace.xyz, 1.0);
    gl_Position = middle + vec4(vCorner * inPlace.w * view.pixel.xy * middle.w, 0.0, 0.0);
}
