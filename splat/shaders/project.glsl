// A Gaussian in space seen by the camera: an ellipse in the picture (Kerbl et al. 2023, section 4).
// Include view.glsl first.

mat3 rotationMatrix(vec4 q) {
    vec3 a = 2.0 * q.xyz * q.xyz;
    vec3 b = 2.0 * vec3(q.x * q.y, q.x * q.z, q.y * q.z);
    vec3 c = 2.0 * q.w * q.xyz;
    return mat3(1.0 - a.y - a.z, b.x + c.z, b.y - c.y,
                b.x - c.z, 1.0 - a.x - a.z, b.z + c.x,
                b.y + c.y, b.z - c.x, 1.0 - a.x - a.y);
}

struct Ellipse {
    float depth;  // in front of the camera; 0: not in the picture
    vec2 centre;  // in clip space after the division
    vec2 axes[2]; // one standard deviation, in pixels
};

/// How many standard deviations away a Gaussian still changes a colour with 8 bits.
float reachOf(float opacity) { return sqrt(2.0 * log(max(255.0 * opacity, 1.0))); }

/// `shape`: the columns are the Gaussian's axes, each as long as its standard deviation.
Ellipse project(vec3 position, mat3 shape, float opacity) {
    Ellipse e;
    e.depth = 0.0;
    e.centre = vec2(0.0);
    e.axes[0] = e.axes[1] = vec2(0.0);
    vec3 p = (view.view * vec4(position, 1.0)).xyz;
    float depth = -p.z;
    if (depth <= view.depth.x) return e;

    // How the picture moves with the position, linear around the centre.
    vec2 slope = p.xy / depth;
    mat3 s = mat3(view.view) * shape;
    vec3 u = view.screen.z / depth * (vec3(s[0].x, s[1].x, s[2].x) + slope.x * vec3(s[0].z, s[1].z, s[2].z));
    vec3 v = view.screen.w / depth * (vec3(s[0].y, s[1].y, s[2].y) + slope.y * vec3(s[0].z, s[1].z, s[2].z));
    // At least about a pixel wide, so that small ones do not flicker.
    float a = dot(u, u) + 0.3, b = dot(u, v), c = dot(v, v) + 0.3;

    float middle = 0.5 * (a + c);
    float radius = length(vec2(0.5 * (a - c), b));
    float large = middle + radius;
    float small = max(middle - radius, 0.1);
    vec2 direction = abs(b) > 1e-4 * middle ? normalize(vec2(b, large - a)) : (a >= c ? vec2(1.0, 0.0) : vec2(0.0, 1.0));
    float longest = 0.5 * max(view.screen.x, view.screen.y); // one right in front of the camera must not cost a frame
    e.axes[0] = min(sqrt(large), longest) * direction;
    e.axes[1] = min(sqrt(small), longest) * vec2(-direction.y, direction.x);

    vec4 clip = view.projection * vec4(p, 1.0);
    e.centre = clip.xy / clip.w;
    vec2 size = 2.0 * reachOf(opacity) * (abs(e.axes[0]) + abs(e.axes[1])) / view.screen.xy;
    // The projection is only right near the view: far beside it, even a small one would be smeared over the picture.
    if (all(lessThan(abs(e.centre), min(1.0 + size, 1.5)))) e.depth = depth;
    return e;
}

/// Corner 0 to 5 of the two triangles around an ellipse, in standard deviations.
vec2 cornerOf(int vertex, float opacity) {
    int i = vertex < 3 ? vertex : (vertex == 3 ? 2 : (vertex == 4 ? 1 : 3));
    return reachOf(opacity) * vec2(i == 1 || i == 3 ? 1.0 : -1.0, i >= 2 ? 1.0 : -1.0);
}
