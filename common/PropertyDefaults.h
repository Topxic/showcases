#pragma once

#include "plr/core/PropertySystem.h"

#include <imgui.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdio>
#include <exception>
#include <fstream>
#include <initializer_list>
#include <string>
#include <vector>

namespace showcase {

namespace detail {
/// Properties are float: print 0.2f as 0.2, not 0.20000000298023224.
inline void roundFloats(nlohmann::json& j) {
    if (j.is_number_float()) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%.6g", j.get<double>());
        j = std::stod(buf);
    } else if (j.is_array()) {
        for (auto& e : j) roundFloats(e);
    }
}
} // namespace detail

/// Makes the current values the new defaults, in memory and in the preset file at `path`.
/// Properties named in `exclude` (e.g. runtime-only ones) are kept in memory but not written.
inline bool overrideDefaults(plr::core::PropertySystem& properties, const std::string& path,
                             std::initializer_list<const char*> exclude = {}) {
    std::vector<plr::core::Property> props = properties.all();
    for (auto& p : props) p.defaultValue = p.value;
    plr::core::PropertySystem updated(props);

    // Same format as the hand-written presets: no "value" field, defaults only.
    nlohmann::json arr = nlohmann::json::parse(updated.toJsonString());
    nlohmann::json out = nlohmann::json::array();
    for (auto& j : arr) {
        const std::string name = j.at("name");
        if (std::any_of(exclude.begin(), exclude.end(), [&](const char* e) { return name == e; }))
            continue;
        j.erase("value");
        for (const char* key : {"default", "min", "max"}) detail::roundFloats(j[key]);
        out.push_back(std::move(j));
    }

    std::ofstream f(path);
    if (!f) {
        std::fprintf(stderr, "[showcase] cannot write %s\n", path.c_str());
        return false;
    }
    f << out.dump(4);
    properties = std::move(updated);
    return true;
}

/// "Override Defaults" button for the current ImGui window. Desktop only: on the web the presets
/// live in the in-memory file system and would be lost on reload.
inline bool overrideDefaultsButton(plr::core::PropertySystem& properties, const std::string& path,
                                   std::initializer_list<const char*> exclude = {}) {
#ifdef __EMSCRIPTEN__
    (void)properties, (void)path, (void)exclude;
    return false;
#else
    if (!ImGui::Button("Override Defaults")) return false;
    try {
        return overrideDefaults(properties, path, exclude);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[showcase] override defaults failed: %s\n", e.what());
        return false;
    }
#endif
}

} // namespace showcase
