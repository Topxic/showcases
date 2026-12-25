// What all shaders of a training step share; StepBlock in Trainer.h.
layout(std140, set = 0, binding = 0) uniform Step {
    vec4 right, down, forward; // the camera's axes, and where the world's origin is along them
    vec4 lens;                 // xy: focal length, zw: centre, in pixels
    ivec4 size;                // xy: of the picture in pixels, z: tiles in a row, w: tiles
    ivec4 splats;              // x: how many, y: numbers for each, z: degree of the colour, w: most pairs
    vec4 depth;                // x: nearest, y: sort steps per unit of log(depth), z: faintest opacity drawn
    vec4 background;           // rgb, w: weight of the structural difference in the loss
    vec4 rates;                // of learning: position, scale, rotation, opacity
    vec4 colorRates;           // x: colour, y: its view-dependent part, zw: corrections of the running means
    vec4 pull;                 // x: gradient of the mean over the picture, y: opacity, z: scale, w: random walk
    uvec4 seed;
} step_;

const int kTile = 16;
const float kOpaque = 2e-3; // less light than this, half a step of a colour byte, is not followed any further
const int kCoefficients = 11; // where the colour starts among the numbers of a Gaussian:
                              // position 0, log(scale) 3, rotation 6, opacity 10

struct Ellipse {
    vec2 centre;  // in pixels
    vec2 extent;  // half the size of the box around it; negative: not in the picture
    vec3 whiten;  // x, y, z: turns an offset d into standard deviations (x d.x, y d.x + z d.y)
    vec3 color;
    float opacity;
    float reach2; // squared distance where it ends, in standard deviations
};

Ellipse unpackEllipse(vec4 a, vec4 b, vec4 c) { return Ellipse(a.xy, a.zw, b.xyz, c.xyz, b.w, c.w); }

/// First and last tile that an ellipse touches.
ivec4 tilesOf(vec2 centre, vec2 extent) {
    ivec2 last = (step_.size.xy - 1) / kTile;
    ivec2 a = clamp(ivec2(floor((centre - extent) / float(kTile))), ivec2(0), last);
    ivec2 b = clamp(ivec2(floor((centre + extent) / float(kTile))), ivec2(0), last);
    return ivec4(a, b);
}
