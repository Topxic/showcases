// Which part of a noise volume a fragment pass works on; see cloud/FragmentNoise.h.
layout(std140, set = 0, binding = 1) uniform Slice {
    int resolution; // texels along each axis of the volume
    int slice;      // z of the slice being rendered, or the axis in reduceRow.frag
};
