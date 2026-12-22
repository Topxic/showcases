// Tileable fractal Perlin noise (gradient noise with periodic wrap, summed over octaves).

const vec3 gradients[12] = vec3[12](
    vec3(1, 1, 0), vec3(-1, 1, 0), vec3(1, -1, 0), vec3(-1, -1, 0),
    vec3(1, 0, 1), vec3(-1, 0, 1), vec3(1, 0, -1), vec3(-1, 0, -1),
    vec3(0, 1, 1), vec3(0, -1, 1), vec3(0, 1, -1), vec3(0, -1, -1));

vec3 fade(vec3 t) { return t * t * t * (t * (t * 6.0 - 15.0) + 10.0); }

ivec3 wrapPeriod(ivec3 p, ivec3 period) { return posMod(p, period); }

float corner(ivec3 cell, ivec3 period, uint seed, vec3 offset) {
    uint h = hashUvec3(uvec3(wrapPeriod(cell, period)), seed);
    return dot(gradients[h % 12u], offset);
}

float noisePerlin(vec3 position, ivec3 period, uint seed) {
    ivec3 base = ivec3(floor(position));
    vec3 f = fract(position);
    vec3 u = fade(f);

    float v000 = corner(base, period, seed, f);
    float v100 = corner(base + ivec3(1, 0, 0), period, seed, f - vec3(1, 0, 0));
    float v010 = corner(base + ivec3(0, 1, 0), period, seed, f - vec3(0, 1, 0));
    float v110 = corner(base + ivec3(1, 1, 0), period, seed, f - vec3(1, 1, 0));
    float v001 = corner(base + ivec3(0, 0, 1), period, seed, f - vec3(0, 0, 1));
    float v101 = corner(base + ivec3(1, 0, 1), period, seed, f - vec3(1, 0, 1));
    float v011 = corner(base + ivec3(0, 1, 1), period, seed, f - vec3(0, 1, 1));
    float v111 = corner(base + ivec3(1, 1, 1), period, seed, f - vec3(1, 1, 1));

    float x00 = mix(v000, v100, u.x);
    float x10 = mix(v010, v110, u.x);
    float x01 = mix(v001, v101, u.x);
    float x11 = mix(v011, v111, u.x);
    return mix(mix(x00, x10, u.y), mix(x01, x11, u.y), u.z);
}

float noiseValue(ivec3 id, ivec3 res) {
    // The base lattice must have a whole number of cells across the texture, otherwise the
    // wrap period (an int) disagrees with the sampled domain and the seam shows.
    ivec3 octavePeriod = max(ivec3(1), ivec3(round(vec3(res) / scale)));
    vec3 position = vec3(id) * vec3(octavePeriod) / vec3(res);
    float amp = amplitude;
    float value = 0.0;

    for (int i = 0; i < octaveCount; ++i) {
        // Octaves finer than 2 texels per cell cannot be represented and only alias.
        if (any(greaterThan(octavePeriod * 2, res))) break;
        uint octaveSeed = hashUint(uint(i), uint(seed));
        value += noisePerlin(position, octavePeriod, octaveSeed) * amp;
        amp *= persistence;
        position *= float(lacunarity);
        octavePeriod = max(ivec3(1), octavePeriod * lacunarity);
    }
    return value;
}
