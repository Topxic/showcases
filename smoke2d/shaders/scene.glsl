// What drives the smoke: the source, the wind and the obstacles. For applyGravity.comp and the
// passes in webgl/.
#include "obstacles.glsl"

/// The obstacle in a cell, or -1.
int obstacleInCell(ivec2 id) { return obstacleAt(levelPosition(vec2(id) + 0.5)); }

// Smoke permeability of the cell (1: smoke can pass, 0: blocked)
float permeability(ivec2 id) { return obstacleInCell(id) < 0 ? 1.0 : 0.0; }

// Smoke source on the left edge. Returns false for the cells outside it.
bool smokeSource(ivec2 id, out float intensity) {
    float fromCenter = abs(float(id.y) - float(gridResolution.y) / 2.0);
    float sourceHalf = float(gridResolution.y) / 16.0;
    intensity = smoothstep(0.4, 0.95, fromCenter / sourceHalf);
    return id.x == 0 && fromCenter < sourceHalf;
}

// The wind after a restart. It blows from the start, or it would take seconds to bring the first smoke.
vec2 initialVelocity() {
    float strength = length(gravity.xy);
    return strength > 0.0 ? 0.7 * maxVelocity * gravity.xy / strength : vec2(0.0);
}

// The velocities on the left and upper face of a cell. Next to an obstacle the air moves with it.
// Elsewhere gravity accelerates it, also on the last faces of the grid: what flows in on one side
// has to leave on the other.
vec2 drivenVelocity(ivec2 id, vec2 velocity) {
    vec2 driven = clamp(velocity + simDeltaTime * gravity.xy, vec2(-maxVelocity), vec2(maxVelocity));
    int here = obstacleInCell(id);
    int left = here >= 0 ? here : obstacleInCell(id - ivec2(1, 0));
    int above = here >= 0 ? here : obstacleInCell(id - ivec2(0, 1));
    if (left >= 0) driven.x = obstacleVelocity(left, levelPosition(vec2(id) + vec2(0.0, 0.5))).x;
    if (above >= 0) driven.y = obstacleVelocity(above, levelPosition(vec2(id) + vec2(0.5, 0.0))).y;
    return driven;
}
