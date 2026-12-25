// Gaussian splats: a scene as a cloud of soft, coloured ellipsoids. So far the viewer: it unpacks a compressed SPZ
// file on the GPU, sorts the splats by depth for every frame and blends them. Making them from a video comes next.
#include "Panels.h"
#include "Splats.h"
#include "Viewer.h"

#include "plr/core/Camera.h"
#include "plr/core/Controls.h"
#include "plr/core/PropertySystem.h"
#include "plr/platform/App.h"
#include "plr/rhi/Device.h"
#include "plr/ui/FileDialog.h"
#include "plr/ui/Gui.h"

#include <imgui.h>

#include <cmath>
#include <cstdio>
#include <exception>
#include <memory>
#include <string>
#include <vector>

using namespace plr;

namespace {

constexpr glm::vec3 kUp{0, 1, 0};
constexpr glm::vec3 kBackground{0.055f, 0.06f, 0.075f};

class SplatApp final : public platform::App {
public:
    explicit SplatApp(std::string file) : file_(std::move(file)) {}

    void onInit(rhi::Device& device) override {
        device_ = &device;
        ImGui::GetIO().ConfigWindowsMoveFromTitleBarOnly = true; // dragging in the scene turns it
        ui::setSceneHint("Drag to turn, scroll to zoom", "Drag to turn, pinch to zoom");
        properties_ = core::PropertySystem::fromJsonFile(SHOWCASE_DIR "/config/viewProperties.json");
        quality_.init(device, SHOWCASE_DIR "/config/quality.json", {&properties_});
        viewer_ = std::make_unique<splat::Viewer>(device, SHOWCASE_DIR "/shaders/", rhi::Format::RGBA8Unorm);
        dialog_.setFilter({".spz"});
        resizeViewport(ui::initialViewportSize());
        open(file_);
    }

    void onGui() override {
        showcase::performancePanel(dt_, quality_);
        splatPanel();
        ui::propertyPanel("View", properties_, {10, 340}, {310, 170}, [this] {
            ImGui::SameLine();
            if (ImGui::Button("Show all")) showAll();
        });
        const glm::uvec2 size = ui::sceneViewport("Scene", *color_);
        if (size.x > 0 && size.y > 0) pendingViewport_ = quality_.renderSize(size);
    }

    void onUpdate(float dt, const platform::InputState& input) override {
        dt_ = dt;
        retired_.clear(); // ImGui has finished with last frame's textures
        viewer_->update();
        if (pendingViewport_ != viewport_) resizeViewport(pendingViewport_);
        moveCamera(dt, input);
    }

    void onRender() override {
        auto encoder = device_->createCommandEncoder();
        viewer_->prepare(*encoder, camera_, viewport_,
                         {properties_.get<float>("splatSize"), properties_.get<int>("shDegree")});
        rhi::RenderPassDesc desc;
        desc.colorAttachments = {
            {color_.get(), rhi::LoadOp::Clear, {kBackground.x, kBackground.y, kBackground.z, 1.f}}};
        auto pass = encoder->beginRenderPass(desc);
        viewer_->draw(*pass);
        pass->end();
        device_->submit(*encoder);
    }

private:
    void open(const std::string& path) {
        try {
            const std::vector<uint8_t> file = splat::readFile(path);
            const splat::Packed splats = splat::readSpz(file);
            viewer_->show(splats);
            fileBytes_ = file.size();
            // Position, size, rotation, opacity and colour as 32-bit numbers.
            plainBytes_ = splats.size() * size_t(14 + splats.shBytes()) * 4;
            error_.clear();
            showAll();
        } catch (const std::exception& e) {
            error_ = e.what();
            std::fprintf(stderr, "[splat] %s\n", e.what());
        }
    }

    void splatPanel() {
        if (ui::beginPanel("Splat", {10, 170}, {310, 160})) {
            ImGui::Text("%u Gaussians", viewer_->count());
            if (fileBytes_ > 0)
                ImGui::Text("%.1f MB, %.0f times smaller than %.1f MB", double(fileBytes_) / 1e6,
                            double(plainBytes_) / double(fileBytes_), double(plainBytes_) / 1e6);
#ifndef __EMSCRIPTEN__ // the engine cannot reach the visitor's own files yet
            if (ImGui::Button("Open...")) dialog_.open(ui::FileDialog::Mode::Open, SHOWCASE_DIR "/config");
#endif
            if (!error_.empty()) {
                ImGui::PushTextWrapPos(0.f);
                ImGui::TextColored({1, 0.45f, 0.4f, 1}, "%s", error_.c_str());
                ImGui::PopTextWrapPos();
            }
        }
        ui::endPanel();
        if (dialog_.draw("Open splat")) open(dialog_.selected().string());
    }

    void showAll() {
        const float r = viewer_->radius();
        camera_.setNearFar(0.01f * r, 100 * r);
        orbit_.setRadiusLimits(0.1f * r, 12 * r);
        orbit_.setCenter(viewer_->middle());
        camera_.setUp(kUp);
        camera_.setCenter(viewer_->middle());
        camera_.setEye(viewer_->middle() + glm::normalize(glm::vec3(0.45f, 0.32f, 1.f)) * (3.f * r));
    }

    /// Either mouse button turns, not only the right one.
    void moveCamera(float dt, const platform::InputState& input) {
        const bool held = input.isDown(platform::MouseButton::Left) || input.isDown(platform::MouseButton::Right);
        glm::vec2 drag(input.touchDragX(), input.touchDragY());
        if (held) drag += glm::vec2(input.mouseDeltaX(), input.mouseDeltaY());
        if (held || drag != glm::vec2(0)) properties_.set<bool>("turning", false);
        if (properties_.get<bool>("turning")) drag.x += 25.f * dt;
        platform::InputState turn;
        turn.addTouchDrag(drag.x, drag.y);
        turn.addTouchZoom(input.touchZoom() * std::exp(0.12f * input.scroll())); // the same at every distance
        orbit_.update(camera_, turn, dt);
    }

    void resizeViewport(glm::uvec2 size) {
        // In portrait format the width decides how much is in view.
        const float aspect = std::min(float(size.x) / float(size.y), 1.f);
        camera_.setFovDegrees(std::min(glm::degrees(2 * std::atan(std::tan(glm::radians(25.f)) / aspect)), 85.f));
        if (color_) retired_.push_back(std::move(color_));
        rhi::TextureDesc desc;
        desc.width = size.x;
        desc.height = size.y;
        desc.format = rhi::Format::RGBA8Unorm;
        desc.usage = rhi::TextureUsage::RenderTarget | rhi::TextureUsage::Sampled;
        desc.label = "scene color";
        color_ = device_->createTexture(desc);
        viewport_ = pendingViewport_ = size;
    }

    std::string file_;
    rhi::Device* device_ = nullptr;
    core::PropertySystem properties_;
    showcase::QualityControl quality_;
    std::unique_ptr<splat::Viewer> viewer_;
    ui::FileDialog dialog_;
    std::string error_;
    size_t fileBytes_ = 0, plainBytes_ = 0;

    core::PerspectiveCamera camera_{{0, 0, 1}, {0, 0, 0}, kUp};
    core::OrbitalControls orbit_{0.005f, 0.1f, {0, 0, 0}, kUp};

    std::unique_ptr<rhi::Texture> color_;
    std::vector<std::unique_ptr<rhi::Texture>> retired_;
    glm::uvec2 viewport_{1, 1}, pendingViewport_{1, 1};
    float dt_ = 0;
};

} // namespace

int main(int argc, char** argv) { // splat [file.spz]
    platform::AppConfig config;
    config.title = "splat";
    config.width = 1600;
    config.height = 900;
    return platform::run(config, std::make_unique<SplatApp>(argc > 1 ? argv[1] : SHOWCASE_DIR "/config/sample.spz"));
}
