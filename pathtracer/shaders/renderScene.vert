#version 450

layout(location = 0) out vec2 tc;

// Full-screen triangle; no vertex buffer. tc.y = 0 is the top row of the image.
void main() {
    vec2 uv = vec2(float((gl_VertexIndex << 1) & 2), float(gl_VertexIndex & 2));
    tc = vec2(uv.x, 1.0 - uv.y);
    gl_Position = vec4(uv * 2.0 - 1.0, 0.0, 1.0);
}
