// Tone mapping of the accumulated image, for screenquad.frag and webgl/screenquad.frag.
layout(location = 0) in vec2 tc;
layout(location = 0) out vec4 fragColor;

#ifdef PT_TEXTURES
layout(set = 0, binding = 4) uniform texture2D previewTexture;
vec3 loadPreview(ivec2 id) { return texelFetch(previewTexture, id, 0).rgb; }
#else
layout(std430, set = 0, binding = 4) readonly buffer PreviewBuffer {
    vec4 preview[];
};
vec3 loadPreview(ivec2 id) { return preview[id.y * int(previewResolution.x) + id.x].rgb; }
#endif

#define EXPOSURE 1.0

// The preview has a single sample per pixel: a wide filter turns its noise into soft light. The
// samples are clamped to what the screen can show, or the few that reach the light would bleed.
#define PREVIEW_RADIUS 2
#define PREVIEW_SIGMA 1.0

// Samples after which a pixel no longer shows any of the preview. The first ones are much noisier
// than the filtered preview, so switching at once would make the image flash dark on every stop.
#define PREVIEW_FADE 16.0

vec3 filteredPreview() {
    vec2 position = tc * previewResolution - 0.5;
    ivec2 centre = ivec2(round(position));
    vec3 sum = vec3(0.0);
    float weights = 0.0;
    for (int y = -PREVIEW_RADIUS; y <= PREVIEW_RADIUS; ++y) {
        for (int x = -PREVIEW_RADIUS; x <= PREVIEW_RADIUS; ++x) {
            ivec2 id = centre + ivec2(x, y);
            vec2 d = vec2(id) - position;
            float weight = exp(-dot(d, d) / (2.0 * PREVIEW_SIGMA * PREVIEW_SIGMA));
            id = clamp(id, ivec2(0), ivec2(previewResolution) - 1);
            sum += weight * min(loadPreview(id), vec3(1.0 / EXPOSURE));
            weights += weight;
        }
    }
    return sum / weights;
}

void main() {
    ivec2 id = clamp(ivec2(tc * imageResolution), ivec2(0), ivec2(imageResolution) - 1);
    vec4 pixel = loadPixel(id);
    vec3 hdr = pixel.rgb;
    if (pixel.w < PREVIEW_FADE) { // w: samples in this pixel
        hdr = mix(filteredPreview(), hdr, pixel.w / PREVIEW_FADE);
    }

    vec3 ldr = pow(EXPOSURE * hdr, vec3(1.0 / 2.2));
    fragColor = vec4(ldr, 1.0);
}
