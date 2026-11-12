#ifndef RANDOM_GLSL
#define RANDOM_GLSL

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

#endif // RANDOM_GLSL