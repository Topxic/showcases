layout(std140, set = 0, binding = 0) uniform View {
    mat4 view;
    mat4 projection;
    vec4 eye;
    vec4 screen;  // xy: size in pixels, zw: focal length in pixels
    vec4 depth;   // x: nearest, y: steps per unit of log(depth), z: size of the splats, w: size of a position step
    ivec4 splats; // x: how many, y: degree of the colour in the file, z: degree shown
} view;
