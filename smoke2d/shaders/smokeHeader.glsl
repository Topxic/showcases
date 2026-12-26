// Shared by all 2D smoke passes: the 3D solver (../smoke3d) with the z axis removed.
// Include after `#version 450` and `#extension GL_GOOGLE_include_directive : require`.
//
// Binding layout (one bind group for every pass):
//   0 SmokeParams   1 Iteration (dynamic offset)   2 Obstacles (obstacles.glsl)
//   3 velocity   4 nextVelocity   5 obstacle   6 pressure   7 smoke   8 nextSmoke
// Current/next buffers are swapped on the host by alternating bind groups.
//
// With SMOKE_TEXTURES defined (the fragment passes in webgl/, for WebGL 2, which has no storage
// buffers) the fields are in two textures that the host swaps in the same way:
//   3 flow, (x + 1) * (y + 1) texels: u, v, pressure, obstacle   4 smoke, x * y texels

#define LOCAL_SIZE_X 16
#define LOCAL_SIZE_Y 16 // 256 invocations: the WebGPU default maximum

#define U_FIELD 0
#define V_FIELD 1
#define NEXT_U_FIELD 2
#define NEXT_V_FIELD 3
#define S_FIELD 4
#define P_FIELD 5
#define M_FIELD 6
#define NEXT_M_FIELD 7

#ifdef SMOKE_READ_ONLY
#define SMOKE_BUFFER readonly buffer
#else
#define SMOKE_BUFFER buffer
#endif

layout(std140, set = 0, binding = 0) uniform SmokeParams {
    ivec3 gridResolution; // z is unused (1)
    float gridSpacing;
    float overrelaxation;
    vec3 gravity;
    float density;
    int totalIterations;
    uint showVelocityField;
    uint showPressureField;
    uint interpolate;
    uint reset;
    float simDeltaTime;
    uint upright;     // display.glsl: the wide grid stands on its left end
    vec2 pictureSize; // display.glsl: part of the image that the grid covers, in its middle
};

layout(std140, set = 0, binding = 1) uniform Iteration {
    int currentIteration;
};

#ifdef SMOKE_TEXTURES
layout(set = 0, binding = 3) uniform texture2D flowTexture;
layout(set = 0, binding = 4) uniform texture2D smokeTexture;
#else
layout(std430, set = 0, binding = 3) SMOKE_BUFFER VelocityBuffer { float velocity[]; };
layout(std430, set = 0, binding = 4) SMOKE_BUFFER NextVelocityBuffer { float nextVelocity[]; };
layout(std430, set = 0, binding = 5) SMOKE_BUFFER ObstacleBuffer { float obstacle[]; };
layout(std430, set = 0, binding = 6) SMOKE_BUFFER PressureBuffer { float pressure[]; };
layout(std430, set = 0, binding = 7) SMOKE_BUFFER SmokeBuffer { float smoke[]; };
layout(std430, set = 0, binding = 8) SMOKE_BUFFER NextSmokeBuffer { float nextSmoke[]; };
#endif

const float maxVelocity = 100.0;

#ifdef SMOKE_TEXTURES
float loadField(int x, int y, int field) {
    const ivec2 last = gridResolution.xy - (field == U_FIELD ? ivec2(0, 1) : field == V_FIELD ? ivec2(1, 0) : ivec2(1));
    if (x < 0 || x > last.x || y < 0 || y > last.y) return field == M_FIELD ? 1.0 : 0.0;
    if (field == M_FIELD) return texelFetch(smokeTexture, ivec2(x, y), 0).r;
    const vec4 flow = texelFetch(flowTexture, ivec2(x, y), 0);
    return field == U_FIELD ? flow.x : field == V_FIELD ? flow.y : field == P_FIELD ? flow.z : flow.w;
}
#else
// u and v live in one buffer: [ u | v ].
int countU() { return (gridResolution.x + 1) * gridResolution.y; }

// Index of a sample inside its buffer, or -1 outside the field.
int fieldIndex(int x, int y, int field) {
    const ivec2 r = gridResolution.xy;
    switch (field) {
    case U_FIELD:
    case NEXT_U_FIELD:
        if (x < 0 || x > r.x || y < 0 || y >= r.y) return -1;
        return y * (r.x + 1) + x;
    case V_FIELD:
    case NEXT_V_FIELD:
        if (x < 0 || x >= r.x || y < 0 || y > r.y) return -1;
        return countU() + x * (r.y + 1) + y;
    default: // S, P, M, NEXT_M
        if (x < 0 || x >= r.x || y < 0 || y >= r.y) return -1;
        return x * r.y + y;
    }
}

float loadField(int x, int y, int field) {
    const int idx = fieldIndex(x, y, field);
    if (idx < 0) return (field == M_FIELD || field == NEXT_M_FIELD) ? 1.0 : 0.0;
    switch (field) {
    case U_FIELD:
    case V_FIELD: return velocity[idx];
    case NEXT_U_FIELD:
    case NEXT_V_FIELD: return nextVelocity[idx];
    case S_FIELD: return obstacle[idx];
    case P_FIELD: return pressure[idx];
    case M_FIELD: return smoke[idx];
    case NEXT_M_FIELD: return nextSmoke[idx];
    }
    return 0.0;
}

#ifndef SMOKE_READ_ONLY
void saveField(int x, int y, int field, float value) {
    const int idx = fieldIndex(x, y, field);
    if (idx < 0) return;
    switch (field) {
    case U_FIELD:
    case V_FIELD: velocity[idx] = value; break;
    case NEXT_U_FIELD:
    case NEXT_V_FIELD: nextVelocity[idx] = value; break;
    case S_FIELD: obstacle[idx] = value; break;
    case P_FIELD: pressure[idx] = value; break;
    case M_FIELD: smoke[idx] = value; break;
    case NEXT_M_FIELD: nextSmoke[idx] = value; break;
    }
}
#endif
#endif // SMOKE_TEXTURES

float sampleField(float x, float y, int field) {
    const float h = gridSpacing;
    const float h1 = 1.0 / h;
    const float h2 = h / 2.0;
    const vec2 res = vec2(gridResolution.xy);

    x = clamp(x, h, h * res.x);
    y = clamp(y, h, h * res.y);
    float dx = 0.0, dy = 0.0;

    switch (field) {
    case U_FIELD:
    case NEXT_U_FIELD:
        dy = h2;
        break;
    case V_FIELD:
    case NEXT_V_FIELD:
        dx = h2;
        break;
    default:
        dx = h2;
        dy = h2;
        break;
    }

    const float x0 = min(floor((x - dx) * h1), res.x - 1.0);
    const float tx = h1 * ((x - dx) - x0 * h);
    const float x1 = min(x0 + 1.0, res.x - 1.0);

    const float y0 = min(floor((y - dy) * h1), res.y - 1.0);
    const float ty = h1 * ((y - dy) - y0 * h);
    const float y1 = min(y0 + 1.0, res.y - 1.0);

    const float sx = 1.0 - tx, sy = 1.0 - ty;

    const float c00 = loadField(int(x0), int(y0), field);
    const float c10 = loadField(int(x1), int(y0), field);
    const float c01 = loadField(int(x0), int(y1), field);
    const float c11 = loadField(int(x1), int(y1), field);
    return sx * sy * c00 + tx * sy * c10 + sx * ty * c01 + tx * ty * c11;
}

float avgU(int x, int y) {
    return (loadField(x, y - 1, U_FIELD) + loadField(x, y, U_FIELD)
            + loadField(x + 1, y - 1, U_FIELD) + loadField(x + 1, y, U_FIELD)) / 4.0;
}

float avgV(int x, int y) {
    return (loadField(x - 1, y, V_FIELD) + loadField(x, y, V_FIELD)
            + loadField(x - 1, y + 1, V_FIELD) + loadField(x, y + 1, V_FIELD)) / 4.0;
}
