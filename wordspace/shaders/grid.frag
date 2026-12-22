#version 450
#extension GL_GOOGLE_include_directive : require
#include "view.glsl"

// A floor grid like Blender's: ten times finer lines fade in on the way closer, and the lines
// through the origin have the colours of their axes (x red, y green).
layout(location = 0) in vec3 vWorld;
layout(location = 0) out vec4 outColor;

// Lines every `spacing` units, about a pixel wide; gone where they would be too dense to tell apart.
float lines(vec2 p, vec2 perPixel, float spacing) {
    vec2 d = max(perPixel / spacing, vec2(1e-6));
    vec2 away = abs(fract(p / spacing - 0.5) - 0.5) / d;
    vec2 line = (1.0 - min(away, vec2(1.0))) * (1.0 - smoothstep(vec2(0.08), vec2(0.25), d));
    return max(line.x, line.y);
}

void main() {
    vec2 perPixel = fwidth(vWorld.xy);
    float level = log(max(view.eye.w, 0.01) / 8.0) / log(10.0);
    float fine = pow(10.0, floor(level));
    float closer = 1.0 - fract(level); // 1 = the finest lines have fully arrived

    float line = 0.16 * closer * lines(vWorld.xy, perPixel, fine);
    line = max(line, mix(0.16, 0.34, 1.0 - closer) * lines(vWorld.xy, perPixel, 10.0 * fine));
    line = max(line, 0.34 * lines(vWorld.xy, perPixel, 100.0 * fine));

    vec2 axis = 1.0 - min(abs(vWorld.xy) / max(1.2 * perPixel, vec2(1e-6)), vec2(1.0));
    vec3 color = mix(vec3(0.62, 0.66, 0.74), vec3(0.55, 0.80, 0.25), axis.x); // x = 0 is the y axis
    color = mix(color, vec3(0.95, 0.30, 0.36), axis.y);
    line = max(line, 0.75 * max(axis.x, axis.y));

    line *= 1.0 - smoothstep(1.0, 7.0, distance(vWorld, view.eye.xyz) / (view.eye.w + 0.5 * abs(view.eye.z)));
    if (line < 0.004) discard;
    outColor = vec4(color, line);
}
