// Parameters and hashing of the noise functions, for the compute and the fragment generators.
layout(std140, set = 0, binding = 0) uniform NoiseParams {
    float c1, c2, c3; // Worley octave weights
    int octaveCount;
    float persistence;
    int lacunarity;
    float amplitude;
    float scale;
    int seed;
};

uint hashUint(uint key, uint seed) {
    uint k = key;
    k *= 0x27d4eb2du;
    k ^= (k >> 15u);
    k *= 0x85ebca6bu;
    uint h = seed;
    h ^= k;
    h *= 0x9e3779b1u;
    h ^= h >> 16u;
    return h;
}

uint hashUvec3(uvec3 key, uint seed) {
    uvec3 k = key;
    k *= 0x27d4eb2du;
    k ^= (k >> 15u);
    k *= 0x85ebca6bu;
    uint h = seed;
    h ^= k.x;
    h *= 0x9e3779b1u;
    h ^= k.y;
    h *= 0x9e3779b1u;
    h ^= k.z;
    h *= 0x9e3779b1u;
    h ^= h >> 16u;
    return h;
}

int posMod(int a, int n) {
    int r = a - (a / n) * n;
    return r < 0 ? r + n : r;
}
ivec3 posMod(ivec3 a, ivec3 n) { return ivec3(posMod(a.x, n.x), posMod(a.y, n.y), posMod(a.z, n.z)); }
