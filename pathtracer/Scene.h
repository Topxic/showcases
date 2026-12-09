#pragma once
// Scene list of the path tracer: SDF primitives (sphere, cube, plane) with a transform and a
// material each, loaded from / saved to a JSON scene file.

#define GLM_ENABLE_EXPERIMENTAL
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/gtx/matrix_decompose.hpp>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdint>
#include <fstream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace pathtracer {

// Must match SDF_* in pathtracer.comp.
enum class SdfType : int32_t { Plane = 0, Cube = 1, Sphere = 2 };
constexpr std::array<const char*, 3> kTypeNames{"plane", "cube", "sphere"};

struct Material {
    glm::vec3 color{1.f};
    float roughness = 1.f;      // 0 = perfect mirror, 1 = fully diffuse
    float ior = 0.f;            // index of refraction; 0 = opaque
    glm::vec3 emissionColor{1.f};
    float emissionStrength = 0.f;
    bool checker = false;       // darken every other unit square (ground plane look)
};

struct SceneObject {
    std::string name;
    SdfType type = SdfType::Sphere;
    // Shape, in the object's local frame (before the transform's scale).
    float radius = 0.5f;                 // sphere
    glm::vec3 halfExtents{0.5f};         // cube
    float rounding = 0.f;                // cube corner radius
    // Transform, the source of truth for model(); rotation as XYZ Euler angles in degrees.
    glm::vec3 position{0.f}, rotation{0.f}, scale{1.f};
    Material material;

    glm::mat4 model() const {
        const glm::quat q(glm::radians(rotation));
        return glm::translate(glm::mat4(1.f), position) * glm::mat4_cast(q) *
               glm::scale(glm::mat4(1.f), scale);
    }
    /// After a gizmo edit. Returns false (and keeps the old transform) for degenerate matrices.
    bool setModel(const glm::mat4& m) {
        glm::vec3 s, t, skew;
        glm::vec4 perspective;
        glm::quat q;
        if (std::abs(glm::determinant(m)) < 1e-9f || !glm::decompose(m, s, q, t, skew, perspective))
            return false;
        position = t;
        scale = s;
        rotation = glm::degrees(glm::eulerAngles(q));
        return true;
    }
    /// Smallest axis scale: multiplying the local distance by it keeps the SDF a lower bound.
    float distScale() const { return std::min({std::abs(scale.x), std::abs(scale.y), std::abs(scale.z)}); }
};

inline SceneObject makeObject(SdfType type, std::string name) {
    SceneObject o;
    o.type = type;
    o.name = std::move(name);
    if (type == SdfType::Plane) o.material.checker = true;
    return o;
}

/// Half extents of the object's bounds in its local frame, for box selection. A plane is
/// infinite and has none: it gets an empty box at its origin, so only its origin is testable.
inline glm::vec3 localExtents(const SceneObject& o) {
    switch (o.type) {
    case SdfType::Sphere: return glm::vec3(o.radius);
    case SdfType::Cube: return o.halfExtents;
    default: return glm::vec3(0.f);
    }
}

// std430 layout of SdfObject in pathtracer.comp.
struct GpuSdfObject {
    glm::mat4 invModel;
    glm::vec4 params;           // cube: half extents + rounding, sphere: radius
    glm::vec4 colorRoughness;   // rgb color, a roughness
    glm::vec4 emissionIor;      // rgb emission (color * strength), a ior
    int32_t type;
    uint32_t checker;
    float distScale;
    float pad;
};
static_assert(sizeof(GpuSdfObject) == 128);

inline GpuSdfObject toGpu(const SceneObject& o) {
    glm::vec4 params(0.f);
    if (o.type == SdfType::Cube) params = glm::vec4(o.halfExtents, o.rounding);
    if (o.type == SdfType::Sphere) params.x = o.radius;
    const Material& m = o.material;
    return {glm::inverse(o.model()), params, glm::vec4(m.color, m.roughness),
            glm::vec4(m.emissionColor * m.emissionStrength, m.ior), int32_t(o.type),
            m.checker ? 1u : 0u, o.distScale(), 0.f};
}

// --- CPU copy of the shader's distance functions, for picking objects with the mouse ---

inline float objectDistance(const SceneObject& o, const glm::mat4& invModel, glm::vec3 p) {
    const glm::vec3 q = glm::vec3(invModel * glm::vec4(p, 1.f));
    float d;
    switch (o.type) {
    case SdfType::Plane: d = std::abs(q.y); break;
    case SdfType::Cube: {
        const glm::vec3 b = o.halfExtents - o.rounding;
        const glm::vec3 e = glm::abs(q) - b;
        d = glm::length(glm::max(e, 0.f)) + std::min(std::max(e.x, std::max(e.y, e.z)), 0.f) - o.rounding;
        break;
    }
    default: d = glm::length(q) - o.radius; break;
    }
    return d * o.distScale();
}

struct MarchHit {
    int objIdx = -1; // -1 if the ray left the scene
    float t = 0.f;   // distance travelled to the hit
};

/// Marches the ray against the scene, as rayMarching() does in pathtracer.comp. A hit counts once
/// the surface is within max(epsMin, t * epsPerUnit) - pass epsPerUnit to widen the tolerance with
/// distance the way the shader's hitEpsilon() does, or 0 for a constant one.
inline MarchHit march(const std::vector<SceneObject>& objects, glm::vec3 origin, glm::vec3 dir,
                      int maxSteps, float maxDist, float epsMin, float epsPerUnit) {
    std::vector<glm::mat4> inv;
    inv.reserve(objects.size());
    for (const auto& o : objects) inv.push_back(glm::inverse(o.model()));
    float t = 0.f;
    for (int step = 0; step < maxSteps && t < maxDist; ++step) {
        const glm::vec3 p = origin + dir * t;
        float best = maxDist;
        int bestIdx = -1;
        for (size_t i = 0; i < objects.size(); ++i) {
            const float d = objectDistance(objects[i], inv[i], p);
            if (d < best) best = d, bestIdx = int(i);
        }
        if (bestIdx < 0) return {};
        if (best < std::max(epsMin, t * epsPerUnit)) return {bestIdx, t};
        t += best;
    }
    return {};
}

/// Index of the first object hit by the ray, or -1.
inline int pick(const std::vector<SceneObject>& objects, glm::vec3 origin, glm::vec3 dir,
                int maxSteps, float maxDist) {
    return march(objects, origin, dir, maxSteps, maxDist, 1e-3f, 0.f).objIdx;
}

// --- JSON scene file ---

namespace detail {
inline nlohmann::ordered_json vec(glm::vec3 v) { return {v.x, v.y, v.z}; }
/// Values are float: print 0.2f as 0.2, not 0.20000000298023224.
template <typename Json> void roundFloats(Json& j) {
    if (j.is_number_float()) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%.6g", j.template get<double>());
        j = std::stod(buf);
    } else if (j.is_structured()) {
        for (auto& e : j) roundFloats(e);
    }
}
inline glm::vec3 vec(const nlohmann::json& j, const char* key, glm::vec3 fallback) {
    if (!j.contains(key)) return fallback;
    const auto& a = j.at(key);
    if (!a.is_array() || a.size() != 3) throw std::runtime_error(std::string("expected vec3 for ") + key);
    return {a[0].get<float>(), a[1].get<float>(), a[2].get<float>()};
}
} // namespace detail

inline std::vector<SceneObject> sceneFromJson(const std::string& text) {
    const nlohmann::json root = nlohmann::json::parse(text);
    std::vector<SceneObject> objects;
    for (const auto& j : root.at("objects")) {
        const std::string type = j.at("type");
        const auto it = std::find(kTypeNames.begin(), kTypeNames.end(), type);
        if (it == kTypeNames.end()) throw std::runtime_error("unknown object type: " + type);
        SceneObject o = makeObject(SdfType(it - kTypeNames.begin()), j.value("name", type));
        o.radius = j.value("radius", o.radius);
        o.halfExtents = detail::vec(j, "halfExtents", o.halfExtents);
        o.rounding = j.value("rounding", o.rounding);
        o.position = detail::vec(j, "position", o.position);
        o.rotation = detail::vec(j, "rotation", o.rotation);
        o.scale = detail::vec(j, "scale", o.scale);
        if (j.contains("material")) {
            const auto& m = j.at("material");
            Material& mat = o.material;
            mat.color = detail::vec(m, "color", mat.color);
            mat.roughness = m.value("roughness", mat.roughness);
            mat.ior = m.value("ior", mat.ior);
            mat.emissionColor = detail::vec(m, "emissionColor", mat.emissionColor);
            mat.emissionStrength = m.value("emissionStrength", mat.emissionStrength);
            mat.checker = m.value("checker", mat.checker);
        }
        objects.push_back(std::move(o));
    }
    return objects;
}

inline std::string sceneToJson(const std::vector<SceneObject>& objects) {
    // ordered_json: keep the field order of the hand-written file instead of sorting keys.
    nlohmann::ordered_json arr = nlohmann::ordered_json::array();
    for (const auto& o : objects) {
        nlohmann::ordered_json j;
        j["name"] = o.name;
        j["type"] = kTypeNames[size_t(o.type)];
        if (o.type == SdfType::Sphere) j["radius"] = o.radius;
        if (o.type == SdfType::Cube) {
            j["halfExtents"] = detail::vec(o.halfExtents);
            j["rounding"] = o.rounding;
        }
        j["position"] = detail::vec(o.position);
        j["rotation"] = detail::vec(o.rotation);
        j["scale"] = detail::vec(o.scale);
        const Material& m = o.material;
        j["material"] = nlohmann::ordered_json{{"color", detail::vec(m.color)},
                         {"roughness", m.roughness},
                         {"ior", m.ior},
                         {"emissionColor", detail::vec(m.emissionColor)},
                         {"emissionStrength", m.emissionStrength},
                         {"checker", m.checker}};
        arr.push_back(std::move(j));
    }
    nlohmann::ordered_json root{{"objects", arr}};
    detail::roundFloats(root);
    return root.dump(4);
}

inline std::vector<SceneObject> loadScene(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::stringstream ss;
    ss << f.rdbuf();
    return sceneFromJson(ss.str());
}

inline bool saveScene(const std::vector<SceneObject>& objects, const std::string& path) {
    std::ofstream f(path);
    if (!f) return false;
    f << sceneToJson(objects);
    return bool(f);
}

} // namespace pathtracer
