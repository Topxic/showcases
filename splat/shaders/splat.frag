#version 450

layout(location = 0) in vec2 vCorner;
layout(location = 1) in vec4 vColor;
layout(location = 0) out vec4 outColor;

void main() {
    float opacity = vColor.a * exp(-0.5 * dot(vCorner, vCorner));
    if (opacity < 1.0 / 255.0) discard;
    outColor = vec4(vColor.rgb, opacity);
}
