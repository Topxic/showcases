// Semi-Lagrangian advection, for the advect*.comp passes and those in webgl/.

vec2 advectedVelocity(ivec2 id) {
    float h = gridSpacing;
    float h2 = 0.5 * h;
    float s = loadField(id.x, id.y, S_FIELD);

    float u = loadField(id.x, id.y, U_FIELD);
    float v = loadField(id.x, id.y, V_FIELD);

    // u-component
    if (s != 0.0 && loadField(id.x - 1, id.y, S_FIELD) != 0.0 && id.y < gridResolution.y - 1) {
        float x = float(id.x) * h - simDeltaTime * u;
        float y = float(id.y) * h + h2 - simDeltaTime * avgV(id.x, id.y);
        u = sampleField(x, y, U_FIELD);
    }
    // v-component
    if (s != 0.0 && loadField(id.x, id.y - 1, S_FIELD) != 0.0 && id.x < gridResolution.x - 1) {
        float x = float(id.x) * h + h2 - simDeltaTime * avgU(id.x, id.y);
        float y = float(id.y) * h - simDeltaTime * v;
        v = sampleField(x, y, V_FIELD);
    }
    return vec2(u, v);
}

float advectedSmoke(ivec2 id) {
    // Obstacles take on the smoke around them. If they were empty, they would wipe out what they touch.
    if (loadField(id.x, id.y, S_FIELD) == 0.0)
        return 0.25 * (loadField(id.x - 1, id.y, M_FIELD) + loadField(id.x + 1, id.y, M_FIELD)
                       + loadField(id.x, id.y - 1, M_FIELD) + loadField(id.x, id.y + 1, M_FIELD));

    float h = gridSpacing;
    float h2 = 0.5 * h;

    float u1 = loadField(id.x, id.y, U_FIELD);
    float u2 = loadField(id.x + 1, id.y, U_FIELD);
    float v1 = loadField(id.x, id.y, V_FIELD);
    float v2 = loadField(id.x, id.y + 1, V_FIELD);

    float u = 0.5 * (u1 + u2);
    float v = 0.5 * (v1 + v2);
    float x = float(id.x) * h + h2 - simDeltaTime * u;
    float y = float(id.y) * h + h2 - simDeltaTime * v;
    return sampleField(x, y, M_FIELD);
}
