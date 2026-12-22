#pragma once

#include "plr/core/Quality.h"
#include "plr/platform/Hardware.h"
#include "plr/rhi/Device.h"

#include <glm/glm.hpp>
#include <imgui.h>

#include <cstdio>
#include <string>
#include <vector>

namespace showcase {

/// The app's low / medium / high presets (config/quality.json), starting with the one that suits the
/// hardware. Its widgets are in the Performance panel (Panels.h).
class QualityControl {
public:
    /// Applies the starting quality to `systems`, which must outlive this. Call before creating
    /// anything whose size depends on them.
    void init(const plr::rhi::Device& device, const std::string& path,
              std::vector<plr::core::PropertySystem*> systems) {
        presets_ = plr::core::QualityPresets::fromJsonFile(path);
        systems_ = std::move(systems);
        for (const plr::core::Quality q : plr::core::kQualities)
            matches(q); // throws for a setting without a property: now, not when it is chosen
        const plr::platform::Hardware hardware = plr::platform::detectHardware(device);
        gpu_ = hardware.gpu.empty() ? "unknown GPU" : hardware.gpu;
        suggested_ = plr::platform::suggestQuality(hardware);
        select(plr::platform::requestedQuality().value_or(suggested_));
        std::printf("[showcase] %s quality (%s suggested for %s)\n", plr::core::toString(quality_),
                    plr::core::toString(suggested_), gpu_.c_str());
    }

    /// Size for the render target of a scene that is `size` pixels large on screen.
    glm::uvec2 renderSize(glm::uvec2 size) const {
        return glm::max(glm::uvec2(glm::vec2(size) * presets_.renderScale(quality_) + 0.5f), glm::uvec2(1));
    }

    /// Returns true when another quality was chosen; the properties are already set then.
    bool show() {
        bool changed = false;
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted("Quality");
        const bool custom = !matches(quality_);
        for (const plr::core::Quality q : plr::core::kQualities) {
            ImGui::SameLine();
            if (ImGui::RadioButton(plr::core::toString(q), !custom && q == quality_)) {
                select(q);
                changed = true;
            }
        }
        if (custom) ImGui::TextDisabled("Custom, based on %s", plr::core::toString(quality_));
        else ImGui::TextDisabled("Suggested for this device: %s", plr::core::toString(suggested_));
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", gpu_.c_str());
        return changed;
    }

private:
    void select(plr::core::Quality quality) {
        quality_ = quality;
        presets_.apply(quality, systems_);
    }
    bool matches(plr::core::Quality quality) const {
        const std::vector<const plr::core::PropertySystem*> systems(systems_.begin(), systems_.end());
        return presets_.matches(quality, systems);
    }

    plr::core::QualityPresets presets_;
    std::vector<plr::core::PropertySystem*> systems_;
    plr::core::Quality quality_ = plr::core::Quality::High, suggested_ = plr::core::Quality::High;
    std::string gpu_;
};

} // namespace showcase
