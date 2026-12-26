// Replaces every value by the sum of those before it, for one workgroup.
shared uint values[kBlock];

uint prefixSum(uint i, uint own) {
    values[i] = own;
    memoryBarrierShared();
    barrier();
    for (uint reach = 1u; reach < kBlock; reach <<= 1) {
        uint before = i >= reach ? values[i - reach] : 0u;
        memoryBarrierShared();
        barrier();
        values[i] += before;
        memoryBarrierShared();
        barrier();
    }
    return values[i] - own;
}
