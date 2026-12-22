#version 450

// One word: a square that faces the camera and is cut to a ball in word.frag.
layout(location = 0) in vec4 inPlace; // xyz: position, w: the word is drawn within this distance
layout(location = 1) in vec4 inLook;  // rgb: colour, a: size relative to the others

layout(location = 0) out vec2 vCorner;
layout(location = 1) out vec3 vColor;
layout(location = 2) out float vRadius; // in pixels

layout(std140, set = 0, binding = 0) uniform View {
    mat4 viewProjection;
    vec4 eye;        // w: radius of a word in pixels at the distance fog.x
    vec4 pixel;      // xy: size of a pixel in clip space
    vec4 fog;        // x: distance to the middle of the picture, y: how much further away it is dark
    vec4 background; // rgb
} view;

// The same as Reveal::visibility in WordSet.h.
float visibility(float toCamera, float reveal) {
    float t = clamp((reveal - toCamera) / (0.2 * reveal), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

void main() {
    // Two triangles from the vertex number: 0 1 2, 2 1 3.
    int i = gl_VertexIndex < 3 ? gl_VertexIndex : (gl_VertexIndex == 3 ? 2 : (gl_VertexIndex == 4 ? 1 : 3));
    vCorner = vec2(i == 1 || i == 3 ? 1.0 : -1.0, i >= 2 ? 1.0 : -1.0);

    float toCamera = distance(inPlace.xyz, view.eye.xyz);
    float grown = visibility(toCamera, inPlace.w);
    // Weaker than real perspective, so that near words do not cover the picture.
    float perspective = clamp(pow(view.fog.x / max(toCamera, 0.001), 0.6), 0.45, 3.0);
    float radius = view.eye.w * inLook.a * grown * perspective;

    // Half a pixel more for the smooth edge; tiny words keep a visible core.
    vRadius = radius + 0.5;
    float far = clamp((toCamera - view.fog.x) / view.fog.y, 0.0, 1.0);
    vColor = mix(inLook.rgb, view.background.rgb, 0.75 * far);
    vec4 middle = view.viewProjection * vec4(inPlace.xyz, 1.0);
    gl_Position = middle + vec4(vCorner * vRadius * view.pixel.xy * middle.w, 0.0, 0.0);
    if (grown <= 0.0) gl_Position = vec4(2.0, 2.0, 2.0, 1.0); // outside
}
