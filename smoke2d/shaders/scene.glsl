// Smoke source and obstacles, for applyGravity.comp and the passes in webgl/.

// Smoke source on the left edge. Returns false for the cells outside it.
bool smokeSource(ivec2 id, out float intensity) {
    float fromCenter = abs(float(id.y) - float(gridResolution.y) / 2.0);
    float sourceHalf = float(gridResolution.y) / 16.0;
    intensity = smoothstep(0.4, 0.95, fromCenter / sourceHalf);
    return id.x == 0 && fromCenter < sourceHalf;
}

// Smoke permeability of the cell (1: smoke can pass, 0: blocked)
float permeability(ivec2 id) {
    // Measured in cells of a grid that is 512 high, so that the scene looks the same on every grid.
    float cell = 512.0 / float(gridResolution.y);
    vec2 pos = cell * (vec2(id) - vec2(gridResolution.xy) / 2.0);

    // Center vertical box
    vec2 dist = abs(pos + vec2(20, 0));
    if (dist.x < 10.0 && dist.y < 60.0) return 0.0;

    // End 2 vertical boxes
    dist = abs(pos + vec2(-130, -120));
    if (dist.x < 5.0 && dist.y < 40.0) return 0.0;
    dist = abs(pos + vec2(-130, 120));
    if (dist.x < 5.0 && dist.y < 40.0) return 0.0;

    // 2 small horizontal boxes
    dist = abs(pos + vec2(130, -20));
    if (dist.x < 20.0 && dist.y < 10.0) return 0.0;
    dist = abs(pos + vec2(130, 20));
    if (dist.x < 20.0 && dist.y < 10.0) return 0.0;
    return 1.0;
}

vec2 accelerated(vec2 velocity) {
    return clamp(velocity + simDeltaTime * gravity.xy, vec2(-maxVelocity), vec2(maxVelocity));
}
