#version 450
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_samplerless_texture_functions : require
#define SMOKE_TEXTURES
#include "smokeHeader.glsl"

// forceIncompressibility.comp the other way round. There a cell writes to its four faces; a
// fragment can only write to itself, so here each face asks the cells on its two sides for their
// correction. The red-black ordering makes one of the two sit out, so the result is the same.
layout(location = 0) out vec4 flow;

float permeability(ivec2 id) { return loadField(id.x, id.y, S_FIELD); }

// What the cell adds to its faces, or 0 if it takes no part. `open` is the number of open sides.
float correction(ivec2 id, out float open) {
    open = permeability(id - ivec2(1, 0)) + permeability(id + ivec2(1, 0))
         + permeability(id - ivec2(0, 1)) + permeability(id + ivec2(0, 1));
    if (permeability(id) == 0.0) open = 0.0;
    if (open == 0.0) return 0.0;
    float outflow = loadField(id.x + 1, id.y, U_FIELD) - loadField(id.x, id.y, U_FIELD)
                  + loadField(id.x, id.y + 1, V_FIELD) - loadField(id.x, id.y, V_FIELD);
    return -outflow / open * overrelaxation;
}

void main() {
    ivec2 id = ivec2(gl_FragCoord.xy);
    flow = texelFetch(flowTexture, id, 0);
    float open;
    if (((id.x + id.y) % 2) != currentIteration % 2) {
        // This cell's turn: these are its left and upper face.
        float c = correction(id, open);
        if (open == 0.0) return;
        flow.x -= permeability(id - ivec2(1, 0)) * c;
        flow.y -= permeability(id - ivec2(0, 1)) * c;
        float cp = density * gridSpacing / simDeltaTime;
        float frac = 1.0 / float(currentIteration + 1);
        flow.z = frac * cp * c + (1.0 - frac) * flow.z;
    } else {
        // The neighbours' turn: the right face of the cell before, the lower face of the one above.
        flow.x += permeability(id) * correction(id - ivec2(1, 0), open);
        flow.y += permeability(id) * correction(id - ivec2(0, 1), open);
    }
}
