// The picture of the fields, for quad.frag and webgl/quad.frag.
layout(location = 0) in vec2 tc;
layout(location = 0) out vec4 fragColor;

// The obstacles over the picture, with smooth edges: a dark body with a light rim, which is orange
// while the pointer can move the obstacle. `pixel` is the size of a pixel in the units of `at`.
vec3 withObstacles(vec3 color, vec2 at, float pixel) {
    float nearest = 1e9, highlight = 0.0;
    for (int i = 0; i < obstacleCount.x; ++i) {
        float d = obstacleDistance(obstacles[i], at);
        if (d < nearest) {
            nearest = d;
            highlight = obstacles[i].motion.w;
        }
    }
    vec3 rim = mix(vec3(0.42, 0.47, 0.55), vec3(1.0, 0.6, 0.2), highlight);
    vec3 body = mix(vec3(0.035, 0.04, 0.05), rim, 0.16 * exp(nearest / 6.0));
    vec3 obstacle = mix(body, rim, smoothstep(-1.8 - pixel, -1.8, nearest));
    return mix(obstacle, color, smoothstep(-0.5 * pixel, 0.5 * pixel, nearest));
}

void main() {
    vec2 pixelSize = fwidth(tc);
    vec2 inPicture = (tc - 0.5) / pictureSize + 0.5;
    if (any(lessThan(inPicture, vec2(0.0))) || any(greaterThan(inPicture, vec2(1.0)))) {
        fragColor = vec4(vec3(0.11), 1.0); // like air without smoke
        return;
    }
    vec2 at = upright != 0u ? vec2(1.0 - inPicture.y, inPicture.x) : inPicture;
    vec2 id = gridSpacing * at * vec2(gridResolution.xy);
    ivec2 iid = min(ivec2(at * vec2(gridResolution.xy)), gridResolution.xy - 1);
    vec3 color = vec3(0.11);

    float u, v, p, m;
    if (interpolate != 0u) {
        u = sampleField(id.x, id.y, U_FIELD);
        v = sampleField(id.x, id.y, V_FIELD);
        p = sampleField(id.x, id.y, P_FIELD);
        m = sampleField(id.x, id.y, M_FIELD);
    } else {
        u = loadField(iid.x, iid.y, U_FIELD);
        v = loadField(iid.x, iid.y, V_FIELD);
        p = loadField(iid.x, iid.y, P_FIELD);
        m = loadField(iid.x, iid.y, M_FIELD);
    }

    if (showVelocityField != 0u) {
        color = abs(vec3(u, v, 0.0)) / maxVelocity;
    } else if (showPressureField != 0u) {
        color = vec3(p);
    } else if (m < 0.9) {
        color = vec3(1.0 - m);
    }

    // The grid's width goes along the picture's height when it stands upright.
    float pixel = 512.0 * (upright != 0u ? pixelSize.x / pictureSize.x : pixelSize.y / pictureSize.y);
    fragColor = vec4(withObstacles(color, levelPosition(at * vec2(gridResolution.xy)), pixel), 1.0);
}
