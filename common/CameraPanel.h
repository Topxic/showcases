#pragma once

#include "plr/core/Camera.h"
#include "plr/core/Controls.h"
#include "plr/core/PropertySystem.h"
#include "plr/ui/Gui.h"

#include "PropertyDefaults.h"

#include <string>

namespace showcase {

/// "Camera params" window: eye, center, up and field of view, kept in sync with the camera so
/// that controls and the panel can both change it.
class CameraPanel {
public:
    CameraPanel()
        : properties_(std::vector<plr::core::Property>{
              {"cameraEye", glm::vec3(2.f), glm::vec3(2.f), {}, {}},
              {"cameraCenter", glm::vec3(0.f), glm::vec3(0.f), {}, {}},
              {"cameraUp", glm::vec3(0, 0, 1), glm::vec3(0, 0, 1), {}, {}},
              {"cameraFovDeg", 60.f, 60.f, 1.0, 180.0},
          }) {}

    /// Loads eye, center, up and fov defaults from a preset file and offers "Override Defaults"
    /// to write the current camera back to it. Call applyDefaults() once to start from them.
    explicit CameraPanel(std::string configPath)
        : properties_(plr::core::PropertySystem::fromJsonFile(configPath)),
          configPath_(std::move(configPath)) {
        worldUp_ = properties_.get<glm::vec3>("cameraUp");
    }

    /// Puts the camera and the controls at the preset defaults.
    void applyDefaults(plr::core::Camera& camera, plr::core::OrbitalControls& orbit,
                       plr::core::FreeControls& free) {
        properties_.reset();
        worldUp_ = properties_.get<glm::vec3>("cameraUp");
        camera.setEye(properties_.get<glm::vec3>("cameraEye"));
        camera.setCenter(properties_.get<glm::vec3>("cameraCenter"));
        camera.setUp(worldUp_);
        camera.setFovDegrees(properties_.get<float>("cameraFovDeg"));
        orbit.setCenter(camera.center());
        orbit.setWorldUp(worldUp_);
        free.setWorldUp(worldUp_);
    }

    /// Returns true when the panel changed the camera; controls that keep their own center / world
    /// up must then be synced (see syncControls), or they overwrite the edit on their next update.
    bool show(plr::core::Camera& camera) {
        properties_.set<glm::vec3>("cameraEye", camera.eye());
        properties_.set<glm::vec3>("cameraCenter", camera.center());
        properties_.set<glm::vec3>("cameraUp", camera.up());
        properties_.set<float>("cameraFovDeg", camera.fovDegrees());
        const bool changed = plr::ui::propertyPanel("Camera params", properties_, {10, 650}, {310, 190});
        overrideDefaultsButton();
        if (!changed) return false;
        const glm::vec3 center = properties_.get<glm::vec3>("cameraCenter");
        const glm::vec3 up = properties_.get<glm::vec3>("cameraUp");
        centerEdited_ = center != camera.center();
        // A zero up vector would break lookAt.
        upEdited_ = up != camera.up() && glm::length(up) > 1e-4f;
        camera.setEye(properties_.get<glm::vec3>("cameraEye"));
        camera.setCenter(center);
        if (upEdited_) {
            camera.setUp(up);
            worldUp_ = glm::normalize(up);
        }
        camera.setFovDegrees(properties_.get<float>("cameraFovDeg"));
        return true;
    }

    /// Hands an edited center / up to the controls. Only edited fields: the orbit camera's up is
    /// tilted towards the view direction, so syncing it unchanged would tilt the orbit axis.
    void syncControls(const plr::core::Camera& camera, plr::core::OrbitalControls& orbit,
                      plr::core::FreeControls& free) const {
        if (centerEdited_) orbit.setCenter(camera.center());
        if (upEdited_) {
            orbit.setWorldUp(camera.up());
            free.setWorldUp(camera.up());
        }
    }

private:
    void overrideDefaultsButton() {
        if (configPath_.empty()) return;
        // Begin() on an existing title appends to that window, below "Reset to defaults".
        if (ImGui::Begin("Camera params")) {
            ImGui::SameLine();
            // The camera's up is tilted towards the view direction while orbiting; store the
            // world up the controls use instead, so the next launch orbits the same axis.
            const glm::vec3 shownUp = properties_.get<glm::vec3>("cameraUp");
            properties_.set<glm::vec3>("cameraUp", worldUp_);
            if (!showcase::overrideDefaultsButton(properties_, configPath_))
                properties_.set<glm::vec3>("cameraUp", shownUp);
        }
        ImGui::End();
    }

    plr::core::PropertySystem properties_;
    std::string configPath_;
    glm::vec3 worldUp_{0, 0, 1};
    bool centerEdited_ = false, upEdited_ = false;
};

} // namespace showcase
