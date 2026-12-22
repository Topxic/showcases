// Tileable Worley noise: three feature-point grids (4, 8, 16 cells per axis) weighted by c1..c3.
// The old generator drew feature points with rand(); here they come from a hash so the result is
// reproducible for a given `seed`.

float random01(uint h) { return float(h >> 8u) / 16777216.0; }

float worley(ivec3 pixel, ivec3 res, ivec3 gridRes, uint gridSeed) {
    vec3 cellSize = vec3(res) / vec3(gridRes);
    float maxDistance = length(cellSize);
    float minDistance = maxDistance;
    ivec3 gridCell = ivec3(vec3(pixel) / cellSize);

    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            for (int k = -1; k <= 1; ++k) {
                ivec3 cellIdx = gridCell + ivec3(i, j, k);
                ivec3 wrapped = posMod(cellIdx, gridRes);
                uint cellHash = uint(wrapped.z * gridRes.x * gridRes.y + wrapped.y * gridRes.x + wrapped.x);
                vec3 point = vec3(random01(hashUint(cellHash, gridSeed)),
                                  random01(hashUint(cellHash, gridSeed ^ 0x68bc21ebu)),
                                  random01(hashUint(cellHash, gridSeed ^ 0x02e5be93u)));
                vec3 sampleP = (vec3(cellIdx) + point) * cellSize;
                minDistance = min(minDistance, length(vec3(pixel) - sampleP));
            }
        }
    }
    return 1.0 - minDistance / maxDistance;
}

float noiseValue(ivec3 id, ivec3 res) {
    uint s = uint(seed);
    return c1 * worley(id, res, ivec3(4), hashUint(4u, s))
         + c2 * worley(id, res, ivec3(8), hashUint(8u, s))
         + c3 * worley(id, res, ivec3(16), hashUint(16u, s));
}
