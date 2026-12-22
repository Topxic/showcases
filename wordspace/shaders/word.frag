#version 450

layout(location = 0) in vec2 vCorner;
layout(location = 1) in vec3 vColor;
layout(location = 2) in float vRadius;
layout(location = 0) out vec4 outColor;

void main() {
    float r2 = min(dot(vCorner, vCorner), 1.0);
    float edge = clamp((1.0 - sqrt(r2)) * vRadius, 0.0, 1.0); // one pixel wide
    if (edge < 0.1) discard;
    // Lit from the upper left.
    vec3 normal = vec3(vCorner, sqrt(1.0 - r2));
    float light = 0.55 + 0.55 * max(dot(normal, normalize(vec3(-0.5, 0.6, 0.7))), 0.0);
    outColor = vec4(vColor * light, edge);
}
