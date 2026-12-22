layout(std140, set = 0, binding = 0) uniform View {
    mat4 viewProjection;
    vec4 eye;   // w: distance to the middle of the picture
    vec4 pixel; // xy: size of a pixel in clip space
} view;
