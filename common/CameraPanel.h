#pragma once

#include "darling/core/Camera.h"
#include "darling/core/PropertySystem.h"
#include "darling/ui/Gui.h"

namespace showcase {

/// "Camera params" window: eye, center, up and field of view, kept in sync with the camera so
/// that controls and the panel can both change it.
class CameraPanel {
public:
    CameraPanel()
        : properties_(std::vector<darling::core::Property>{
              {"cameraEye", glm::vec3(2.f), glm::vec3(2.f), {}, {}},
              {"cameraCenter", glm::vec3(0.f), glm::vec3(0.f), {}, {}},
              {"cameraUp", glm::vec3(0, 0, 1), glm::vec3(0, 0, 1), {}, {}},
              {"cameraFovDeg", 60.f, 60.f, 1.0, 180.0},
          }) {}

    void show(darling::core::Camera& camera) {
        properties_.set<glm::vec3>("cameraEye", camera.eye());
        properties_.set<glm::vec3>("cameraCenter", camera.center());
        properties_.set<glm::vec3>("cameraUp", camera.up());
        properties_.set<float>("cameraFovDeg", camera.fovDegrees());
        if (darling::ui::propertyPanel("Camera params", properties_, {10, 650}, {310, 190})) {
            camera.setEye(properties_.get<glm::vec3>("cameraEye"));
            camera.setCenter(properties_.get<glm::vec3>("cameraCenter"));
            camera.setUp(properties_.get<glm::vec3>("cameraUp"));
            camera.setFovDegrees(properties_.get<float>("cameraFovDeg"));
        }
    }

private:
    darling::core::PropertySystem properties_;
};

} // namespace showcase
