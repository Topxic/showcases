#pragma once

#include "darling/ui/Gui.h"

#include <imgui.h>

#include <algorithm>
#include <array>

namespace showcase {

/// FPS readout with a rolling graph (the "Performance" window of the old showcases).
inline void fpsPanel(float dt) {
    static std::array<float, 120> history{};
    static size_t index = 0;
    const float fps = dt > 0.0f ? 1.0f / dt : 0.0f;
    history[index] = fps;
    index = (index + 1) % history.size();

    darling::ui::placeNextWindow({10, 10}, {310, 150});
    ImGui::Begin("Performance");
    ImGui::Text("FPS: %.1f", fps);
    ImGui::PlotLines("FPS Graph", history.data(), static_cast<int>(history.size()),
                     static_cast<int>(index), nullptr, 0.0f, 144.0f, ImVec2(0, 80));
    ImGui::End();
}

} // namespace showcase
