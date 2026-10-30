// Shared by all 3D smoke passes. Include after `#version 450` and
// `#extension GL_GOOGLE_include_directive : require`.
//
// Binding layout (one bind group for every pass, 6 storage buffers to stay within WebGPU's
// default limit of 8):
//   0 SmokeParams (all PropertySystem values)   1 Iteration (dynamic offset)   2 CameraBlock
//   3 velocity   4 nextVelocity   5 obstacle   6 pressure   7 smoke   8 nextSmoke
// The host alternates "current"/"next" by swapping bind groups, so no copy passes exist.

#define LOCAL_SIZE_X 8
#define LOCAL_SIZE_Y 8
#define LOCAL_SIZE_Z 4 // 256 invocations: the WebGPU default maximum

#define U_FIELD 0
#define V_FIELD 1
#define W_FIELD 2
#define NEXT_U_FIELD 3
#define NEXT_V_FIELD 4
#define NEXT_W_FIELD 5
#define S_FIELD 6
#define P_FIELD 7
#define M_FIELD 8
#define NEXT_M_FIELD 9

#ifdef SMOKE_READ_ONLY
#define SMOKE_BUFFER readonly buffer // fragment stage: WebGPU only allows read-only storage there
#else
#define SMOKE_BUFFER buffer
#endif

layout(std140, set = 0, binding = 0) uniform SmokeParams {
    ivec3 gridResolution;
    float gridSpacing;
    float overrelaxation;
    vec3 gravity;
    float density;
    int totalIterations;
    uint showVelocityField;
    uint showPressureField;
    uint interpolate;
    uint reset;
    float thickness;
    int ddaDepth;
    float simDeltaTime;
};

layout(std140, set = 0, binding = 1) uniform Iteration {
    int currentIteration;
};

layout(std140, set = 0, binding = 2) uniform CameraBlock {
    mat4 viewProj;
    vec4 cameraEye;
};

layout(std430, set = 0, binding = 3) SMOKE_BUFFER VelocityBuffer { float velocity[]; };
layout(std430, set = 0, binding = 4) SMOKE_BUFFER NextVelocityBuffer { float nextVelocity[]; };
layout(std430, set = 0, binding = 5) SMOKE_BUFFER ObstacleBuffer { float obstacle[]; };
layout(std430, set = 0, binding = 6) SMOKE_BUFFER PressureBuffer { float pressure[]; };
layout(std430, set = 0, binding = 7) SMOKE_BUFFER SmokeBuffer { float smoke[]; };
layout(std430, set = 0, binding = 8) SMOKE_BUFFER NextSmokeBuffer { float nextSmoke[]; };

const float maxVelocity = 100.0;

// u, v and w live in one buffer: [ u | v | w ].
int countU() { return (gridResolution.x + 1) * gridResolution.y * gridResolution.z; }
int countV() { return gridResolution.x * (gridResolution.y + 1) * gridResolution.z; }

// Index of a sample inside its buffer, or -1 outside the field. Load and save share this so
// the layouts cannot diverge (the old code had two different W layouts).
int fieldIndex(int x, int y, int z, int field) {
    const ivec3 r = gridResolution;
    switch (field) {
    case U_FIELD:
    case NEXT_U_FIELD:
        if (x < 0 || x > r.x || y < 0 || y >= r.y || z < 0 || z >= r.z) return -1;
        return z * ((r.x + 1) * r.y) + y * (r.x + 1) + x;
    case V_FIELD:
    case NEXT_V_FIELD:
        if (x < 0 || x >= r.x || y < 0 || y > r.y || z < 0 || z >= r.z) return -1;
        return countU() + z * (r.x * (r.y + 1)) + x * (r.y + 1) + y;
    case W_FIELD:
    case NEXT_W_FIELD:
        if (x < 0 || x >= r.x || y < 0 || y >= r.y || z < 0 || z > r.z) return -1;
        return countU() + countV() + x * (r.y * (r.z + 1)) + y * (r.z + 1) + z;
    default: // S, P, M, NEXT_M
        if (x < 0 || x >= r.x || y < 0 || y >= r.y || z < 0 || z >= r.z) return -1;
        return z * (r.x * r.y) + x * r.y + y;
    }
}

float loadField(int x, int y, int z, int field) {
    const int idx = fieldIndex(x, y, z, field);
    if (idx < 0) {
        // Outside the grid: no velocity/obstacle/pressure, but smoke-free air.
        return (field == M_FIELD || field == NEXT_M_FIELD) ? 1.0 : 0.0;
    }
    switch (field) {
    case U_FIELD:
    case V_FIELD:
    case W_FIELD: return velocity[idx];
    case NEXT_U_FIELD:
    case NEXT_V_FIELD:
    case NEXT_W_FIELD: return nextVelocity[idx];
    case S_FIELD: return obstacle[idx];
    case P_FIELD: return pressure[idx];
    case M_FIELD: return smoke[idx];
    case NEXT_M_FIELD: return nextSmoke[idx];
    }
    return 0.0;
}

#ifndef SMOKE_READ_ONLY
void saveField(int x, int y, int z, int field, float value) {
    const int idx = fieldIndex(x, y, z, field);
    if (idx < 0) return;
    switch (field) {
    case U_FIELD:
    case V_FIELD:
    case W_FIELD: velocity[idx] = value; break;
    case NEXT_U_FIELD:
    case NEXT_V_FIELD:
    case NEXT_W_FIELD: nextVelocity[idx] = value; break;
    case S_FIELD: obstacle[idx] = value; break;
    case P_FIELD: pressure[idx] = value; break;
    case M_FIELD: smoke[idx] = value; break;
    case NEXT_M_FIELD: nextSmoke[idx] = value; break;
    }
}
#endif

float sampleField(float x, float y, float z, int field) {
    const float h = gridSpacing;
    const float h1 = 1.0 / h;
    const float h2 = h / 2.0;
    const vec3 res = vec3(gridResolution);

    x = clamp(x, h, h * res.x);
    y = clamp(y, h, h * res.y);
    z = clamp(z, h, h * res.z);
    float dx = 0.0, dy = 0.0, dz = 0.0;

    switch (field) {
    case U_FIELD:
    case NEXT_U_FIELD:
        dy = h2;
        dz = h2;
        break;
    case V_FIELD:
    case NEXT_V_FIELD:
        dx = h2;
        dz = h2;
        break;
    case W_FIELD:
    case NEXT_W_FIELD:
        dx = h2;
        dy = h2;
        break;
    default:
        dx = h2;
        dy = h2;
        dz = h2;
        break;
    }

    const float x0 = min(floor((x - dx) * h1), res.x - 1.0);
    const float tx = h1 * ((x - dx) - x0 * h);
    const float x1 = min(x0 + 1.0, res.x - 1.0);

    const float y0 = min(floor((y - dy) * h1), res.y - 1.0);
    const float ty = h1 * ((y - dy) - y0 * h);
    const float y1 = min(y0 + 1.0, res.y - 1.0);

    const float z0 = min(floor((z - dz) * h1), res.z - 1.0);
    const float tz = h1 * ((z - dz) - z0 * h);
    const float z1 = min(z0 + 1.0, res.z - 1.0);

    const float sx = 1.0 - tx, sy = 1.0 - ty, sz = 1.0 - tz;

    const float c000 = loadField(int(x0), int(y0), int(z0), field);
    const float c100 = loadField(int(x1), int(y0), int(z0), field);
    const float c010 = loadField(int(x0), int(y1), int(z0), field);
    const float c110 = loadField(int(x1), int(y1), int(z0), field);
    const float c001 = loadField(int(x0), int(y0), int(z1), field);
    const float c101 = loadField(int(x1), int(y0), int(z1), field);
    const float c011 = loadField(int(x0), int(y1), int(z1), field);
    const float c111 = loadField(int(x1), int(y1), int(z1), field);

    const float c00 = sx * c000 + tx * c100;
    const float c10 = sx * c010 + tx * c110;
    const float c01 = sx * c001 + tx * c101;
    const float c11 = sx * c011 + tx * c111;

    const float c0 = sy * c00 + ty * c10;
    const float c1 = sy * c01 + ty * c11;
    return sz * c0 + tz * c1;
}

float avgU(int x, int y, int z) {
    float a = loadField(x, y - 1, z, U_FIELD);
    a += loadField(x, y, z, U_FIELD);
    a += loadField(x + 1, y - 1, z, U_FIELD);
    a += loadField(x + 1, y, z, U_FIELD);

    a += loadField(x, y - 1, z - 1, U_FIELD);
    a += loadField(x, y, z - 1, U_FIELD);
    a += loadField(x + 1, y - 1, z - 1, U_FIELD);
    a += loadField(x + 1, y, z - 1, U_FIELD);
    return a / 8.0;
}

float avgV(int x, int y, int z) {
    // The old code assigned with `=` instead of `+=` here, so only the last sample counted.
    float a = loadField(x - 1, y, z, V_FIELD);
    a += loadField(x, y, z, V_FIELD);
    a += loadField(x - 1, y + 1, z, V_FIELD);
    a += loadField(x, y + 1, z, V_FIELD);

    a += loadField(x - 1, y, z - 1, V_FIELD);
    a += loadField(x, y, z - 1, V_FIELD);
    a += loadField(x - 1, y + 1, z - 1, V_FIELD);
    a += loadField(x, y + 1, z - 1, V_FIELD);
    return a / 8.0;
}

float avgW(int x, int y, int z) {
    float a = loadField(x, y - 1, z, W_FIELD);
    a += loadField(x, y, z, W_FIELD);
    a += loadField(x, y - 1, z + 1, W_FIELD);
    a += loadField(x, y, z + 1, W_FIELD);

    a += loadField(x - 1, y - 1, z, W_FIELD);
    a += loadField(x - 1, y, z, W_FIELD);
    a += loadField(x - 1, y - 1, z + 1, W_FIELD);
    a += loadField(x - 1, y, z + 1, W_FIELD);
    return a / 8.0;
}
