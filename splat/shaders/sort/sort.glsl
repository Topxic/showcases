// Radix sort of keys with values, 4 bits a pass, lowest first. Needs no subgroups and nothing from the order in
// which the GPU runs workgroups, which WebGPU does not promise. Each pass is five dispatches (Sort.h):
// count, sum, spread, scan, scatter.
const uint kBlock = 256u; // keys that one workgroup handles, and counters that one scan group adds up
const uint kDigits = 16u;

layout(std140, set = 0, binding = 0) uniform Pass {
    uint shift; // of the digit that this pass sorts by
} pass_;
layout(std430, set = 0, binding = 7) readonly buffer Size {
    uint count;  // keys
    uint blocks; // of keys
} size_;
layout(std430, set = 0, binding = 1) buffer KeysIn { uint keysIn[]; };
layout(std430, set = 0, binding = 2) buffer ValuesIn { uint valuesIn[]; };
layout(std430, set = 0, binding = 3) buffer KeysOut { uint keysOut[]; };
layout(std430, set = 0, binding = 4) buffer ValuesOut { uint valuesOut[]; };
// First how many keys of a block have a digit, then where they go: all blocks of digit 0, of digit 1, ...
layout(std430, set = 0, binding = 5) buffer Counters { uint counters[]; };
layout(std430, set = 0, binding = 6) buffer Sums { uint sums[]; }; // of kBlock counters each

uint digitOf(uint key) { return (key >> pass_.shift) & (kDigits - 1u); }
