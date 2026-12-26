// The obstacles of the level, which the host moves (../Level.h). They are measured in cells of a grid
// that is 512 high, with the origin in the middle, so that the scene looks the same on every grid.

#define MAX_OBSTACLES 24 // kMaxObstacles in Level.h

#define SHAPE_BOX 0
#define SHAPE_DROP 1
#define SHAPE_ROTOR 2

struct Obstacle {
    vec4 place;  // centre, cosine and sine of the angle
    vec4 shape;  // kind, then three numbers that depend on it (see obstacleDistance)
    vec4 motion; // velocity, turning speed, highlight (0 to 1)
};

layout(std140, set = 0, binding = 2) uniform Obstacles {
    ivec4 obstacleCount; // x
    Obstacle obstacles[MAX_OBSTACLES];
};

/// Size of a cell in the units of the obstacles.
float cellSize() { return 512.0 / float(gridResolution.y); }

/// Position in the units of the obstacles; `at` is in cells from the corner of the grid.
vec2 levelPosition(vec2 at) { return cellSize() * (at - 0.5 * vec2(gridResolution.xy)); }

float segmentDistance(vec2 p, float len) { return length(vec2(p.x - clamp(p.x, 0.0, len), p.y)); }

/// Signed distance to an obstacle, negative inside.
float obstacleDistance(Obstacle o, vec2 at) {
    vec2 d = at - o.place.xy;
    vec2 p = vec2(o.place.z * d.x + o.place.w * d.y, o.place.z * d.y - o.place.w * d.x);
    vec3 size = o.shape.yzw;
    int kind = int(o.shape.x);
    if (kind == SHAPE_DROP) {
        // A round nose of radius size.x and a tail of radius size.y, size.z behind it.
        p = vec2(abs(p.y), p.x);
        float b = (size.x - size.y) / size.z;
        float a = sqrt(1.0 - b * b);
        float k = dot(p, vec2(-b, a));
        if (k < 0.0) return length(p) - size.x;
        if (k > a * size.z) return length(p - vec2(0.0, size.z)) - size.y;
        return dot(p, vec2(a, b)) - size.x;
    }
    if (kind == SHAPE_ROTOR) {
        // size.z blades of length size.x and half width size.y, on a hub.
        float slice = 6.2831853 / size.z;
        float angle = length(p) > 0.0 ? atan(p.y, p.x) : 0.0;
        angle -= slice * floor(angle / slice + 0.5);
        float blade = segmentDistance(length(p) * vec2(cos(angle), sin(angle)), size.x - size.y) - size.y;
        return min(blade, length(p) - 2.2 * size.y);
    }
    // Box: half size, and the radius of its corners. A circle is a box of no size.
    vec2 q = abs(p) - size.xy + size.z;
    return length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - size.z;
}

/// The obstacle that covers a position, or -1.
int obstacleAt(vec2 at) {
    for (int i = 0; i < obstacleCount.x; ++i)
        if (obstacleDistance(obstacles[i], at) < 0.0) return i;
    return -1;
}

/// How fast an obstacle moves at a position, in the units of the velocity field.
vec2 obstacleVelocity(int i, vec2 at) {
    vec4 motion = obstacles[i].motion;
    vec2 arm = at - obstacles[i].place.xy;
    return (motion.xy + motion.z * vec2(-arm.y, arm.x)) * gridSpacing / cellSize();
}
