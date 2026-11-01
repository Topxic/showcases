#define PI 3.14159

// PCG hash (Jarzynski & Olano, "Hash Functions for GPU Rendering")
uint pcg(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word  = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

uint hash(uint a, uint b)                   { return pcg(a ^ pcg(b)); }
uint hash(uint a, uint b, uint c)           { return pcg(a ^ pcg(b ^ pcg(c))); }
uint hash(uint a, uint b, uint c, uint d)   { return pcg(a ^ pcg(b ^ pcg(c ^ pcg(d)))); }

// uint -> float in [0, 1)
float toFloat(uint h) {
    return float(h >> 8u) * (1.0 / 16777216.0); // 24 bits = exact float mantissa
}

vec2 sampleDisk(uint seed) {
    float r1 = toFloat(seed);
    float r2 = toFloat(hash(uint(r1 * seed), seed));
    r2 *= 2.0 * PI;
    return r1 * vec2(cos(r2), sin(r2));
}

vec2 sampleStratified(vec2 idx, int n, uint seed) {
    float x = toFloat(hash(uint(idx.x), seed)) * float(n);
    float y = toFloat(hash(uint(idx.y), seed)) * float(n);
    return vec2((idx.x + x) / float(n), (idx.y + y) / float(n));
}

vec3 sampleHemisphere(vec3 dir, float roughness, uint seed) {
    float r1 = toFloat(seed);
    float r2 = toFloat(hash(uint(r1 * seed), seed));
    float theta = roughness * roughness * r2 * PI / 2.0;
    float phi = r1 * 2.0 * PI;

    float x = sin(theta) * cos(phi);
    float y = cos(theta);
    float z = sin(theta) * sin(phi);

    vec3 tangent;
    if (abs(dir.y) < 0.999) {
        tangent = vec3(0, 1, 0);
    } else {
        tangent = vec3(1, 0, 0);
    }
    vec3 bitangent = normalize(cross(dir, tangent));
    return normalize(x * tangent + y * dir + z * bitangent);
}
