#version 450

layout(location = 0) in vec2 vCorner;
layout(location = 1) in vec4 vLight;
layout(location = 2) in float vOpacity;
layout(location = 3) in float vRadius;
layout(location = 0) out vec4 outColor;

void main() {
    float emittance = vLight.a;
    float r = length(vCorner);
    float reach = mix(3.0, 7.0, emittance);
    if (r >= reach) discard;

    float soft = max(0.35, 1.0 / vRadius); // at least a pixel
    float core = 1.0 - smoothstep(1.0 - soft, 1.0 + 0.5 * soft, r);
    float fall = 1.0 - r / reach;
    float glow = fall * fall * fall * mix(0.15, 0.95, emittance);
    // Strong light looks white in the middle, whatever its colour.
    float heat = mix(0.05, 0.9, emittance * emittance) * (1.0 - smoothstep(0.0, mix(0.8, 1.3, emittance), r));
    outColor = vec4(mix(vLight.rgb, vec3(1.0), heat), max(core, glow) * vOpacity);
}
