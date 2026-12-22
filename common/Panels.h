#pragma once

#include "QualityControl.h"

#include "plr/ui/Gui.h"

#include <imgui.h>

#include <algorithm>
#include <array>
#include <cstdlib>

namespace showcase {

/// True when the app runs as a render regression test (the engine's frame capture sets a fixed
/// frame time, PLR_FIXED_DT). Apps then replace per-launch randomness with fixed values.
inline bool deterministicRun() {
    const char* dt = std::getenv("PLR_FIXED_DT");
    return dt && *dt;
}

/// The quality presets, and an FPS readout with a rolling graph (the "Performance" window of the old
/// showcases). Returns true when another quality was chosen.
inline bool performancePanel(float dt, QualityControl& quality) {
    static std::array<float, 120> history{};
    static size_t index = 0;
    const float fps = dt > 0.0f ? 1.0f / dt : 0.0f;
    history[index] = fps;
    index = (index + 1) % history.size();

    bool changed = false;
    if (plr::ui::beginPanel("Performance", {10, 10}, {310, 150})) {
        changed = quality.show();
        ImGui::Text("FPS: %.1f", fps);
        ImGui::PlotLines("FPS Graph", history.data(), static_cast<int>(history.size()),
                         static_cast<int>(index), nullptr, 0.0f, 144.0f, ImVec2(0, 42));
    }
    plr::ui::endPanel();
    return changed;
}

/// How to use the orbit / fly camera, shown over the scene for the first seconds.
inline void showCameraHint() {
    plr::ui::setSceneHint("Right-drag to turn, scroll to zoom, F2 to fly", "Drag to turn, pinch to zoom");
}

} // namespace showcase
