// Gaussian splats: a scene as a cloud of soft, coloured ellipsoids. So far the viewer: it unpacks a compressed SPZ
// file on the GPU, sorts the splats by depth for every frame and blends them. In the browser it also makes them from a
// video: web/make.js finds the cameras and hands photos over to splat_train() below.
#include "LiveTraining.h"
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

#ifdef __EMSCRIPTEN__
#include <emscripten.h>
#endif

#include <cmath>
#include <cstdio>
#include <exception>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

using namespace plr;

namespace {

constexpr glm::vec3 kUp{0, 1, 0};
/// Where to look from first. SPZ files do not say, and rooms look like nothing from outside.
struct View {
    glm::vec3 eye, target;
};
constexpr View kSampleView{{-3.0f, 1.0f, 1.4f}, {0, -1.1f, 0}}; // of config/sample.spz: from the filmed side of the table
constexpr const char* kSample = SHOWCASE_DIR "/config/sample.spz";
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
#ifdef __EMSCRIPTEN__
        if (device.features().compute) EM_ASM({ import(new URL('splat.make/make.js', document.baseURI)); });
#endif
    }

    // Making a splat. The page asks for a video, finds the cameras and then calls these.

    /// A picture that the training may use, 4 bytes a pixel.
    void addPicture(std::string name, glm::uvec2 size, const uint32_t* pixels) {
        pictures_[std::move(name)] = {size, std::vector<uint32_t>(pixels, pixels + size_t(size.x) * size.y)};
    }

    /// Starts with the pictures that COLMAP found a camera for. `folder` holds its three files.
    void train(const std::string& folder, const splat::Training& training) {
        stopTraining();
        std::vector<splat::Colmap::Lens> lenses;
        splat::Scene scene = splat::Colmap::read(folder, lenses);
        std::vector<splat::Photo> photos;
        for (size_t i = 0; i < scene.photos.size(); ++i) {
            const auto picture = pictures_.find(scene.photos[i].name);
            if (picture == pictures_.end()) continue;
            splat::Colmap::setPicture(scene.photos[i], lenses[i], picture->second.size, picture->second.pixels);
            photos.push_back(std::move(scene.photos[i]));
            pictures_.erase(picture); // a phone has no room for them twice
        }
        pictures_.clear();
        std::sort(photos.begin(), photos.end(), [](const auto& a, const auto& b) { return a.name < b.name; });
        scene.photos = std::move(photos);
        splat::settle(scene);
        training_ = std::make_unique<splat::LiveTraining>(*device_, SHOWCASE_DIR "/shaders/", std::move(scene), training);
        made_.clear();
        fileBytes_ = 0;
        error_.clear();
        properties_.set<bool>("turning", false);
        start_ = fromPhoto();
        lookFrom(start_);
    }

    /// Keeps showing the last picture, so that the page has the GPU to itself while it looks for the cameras.
    void pause(bool paused) { paused_ = paused; }

    void stopTraining() {
        if (!training_) return;
        training_->stop();
        stopping_.push_back(std::move(training_));
    }
    splat::LiveTraining* training() { return training_.get(); }
    /// The file of the splat that was made last.
    const std::vector<uint8_t>& made() const { return made_; }
    /// What it would take without compression.
    size_t plainSize() const { return plainBytes_; }

    void onGui() override {
        showcase::performancePanel(dt_, quality_);
        splatPanel();
        ui::propertyPanel("View", properties_, {10, 340}, {310, 170}, [this] {
            ImGui::SameLine();
            if (ImGui::Button("Back to start")) lookFrom(start_);
        });
        const glm::uvec2 size = ui::sceneViewport("Scene", *color_);
        if (size.x > 0 && size.y > 0) pendingViewport_ = quality_.renderSize(size);
    }

    void onUpdate(float dt, const platform::InputState& input) override {
        dt_ = dt;
        retired_.clear(); // ImGui has finished with last frame's textures
        viewer_->update();
        std::erase_if(stopping_, [](const auto& t) { return t->idle(); });
        if (training_) followTraining();
        if (pendingViewport_ != viewport_) resizeViewport(pendingViewport_);
        moveCamera(dt, input);
    }

    void onRender() override {
        if (paused_ || (training_ && !changed())) return;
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
    void followTraining() {
        training_->update();
        const std::optional<splat::Cloud> cloud = training_->take();
        if (!cloud || cloud->size() == 0) return;
        splat::Packed splats = splat::pack(*cloud);
        if (training_->finished()) {
            const size_t trained = splats.size();
            splats = splat::tidy(splats);
            made_ = splat::writeSpz(splats);
            setSizes(splats, made_.size(), trained);
        }
        viewer_->show(splats);
        shown_.reset();
    }

    /// Whether the next picture differs from the last one. If not, the training gets the time that drawing it takes.
    bool changed() {
        const Shown now{camera_.viewMatrix(), viewport_, properties_.get<float>("splatSize"), properties_.get<int>("shDegree")};
        if (shown_ == now) return false;
        shown_ = now;
        return true;
    }

    void setSizes(const splat::Packed& splats, size_t fileBytes, size_t count) {
        fileBytes_ = fileBytes;
        // Position, size, rotation, opacity and colour as 32-bit numbers.
        plainBytes_ = count * size_t(14 + splats.shBytes()) * 4;
    }

    void open(const std::string& path) {
        try {
            const std::vector<uint8_t> file = splat::readFile(path);
            const splat::Packed splats = splat::readSpz(file);
            viewer_->show(splats);
            setSizes(splats, file.size(), splats.size());
            error_.clear();
            start_ = path == kSample ? kSampleView : outside();
            lookFrom(start_);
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
            if (training_ && !training_->finished())
                ImGui::Text("Training: step %d of %d", training_->steps(), training_->goal());
            if (!error_.empty()) {
                ImGui::PushTextWrapPos(0.f);
                ImGui::TextColored({1, 0.45f, 0.4f, 1}, "%s", error_.c_str());
                ImGui::PopTextWrapPos();
            }
        }
        ui::endPanel();
        if (dialog_.draw("Open splat")) open(dialog_.selected().string());
    }

    /// Far enough away to see most of the Gaussians.
    View outside() const {
        return {viewer_->middle() + glm::normalize(glm::vec3(0.45f, 0.32f, 1.f)) * (3.f * viewer_->radius()), viewer_->middle()};
    }

    /// Where the camera was in the middle of the video. What it did not see is a blur.
    View fromPhoto() const {
        const splat::Scene& scene = training_->scene();
        return {scene.photos[scene.photos.size() / 2].eye(), splat::lookedAt(scene)};
    }

    void lookFrom(const View& view) {
        const float distance = std::max(glm::distance(view.eye, view.target), 1e-3f);
        camera_.setNearFar(0.003f * distance, 1000 * distance);
        orbit_.setRadiusLimits(0.03f * distance, 4 * distance);
        orbit_.setCenter(view.target);
        camera_.setUp(kUp);
        camera_.setCenter(view.target);
        camera_.setEye(view.eye);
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
    View start_{};
    rhi::Device* device_ = nullptr;
    core::PropertySystem properties_;
    showcase::QualityControl quality_;
    std::unique_ptr<splat::Viewer> viewer_;
    ui::FileDialog dialog_;

    struct Shown {
        glm::mat4 view;
        glm::uvec2 viewport;
        float size;
        int shDegree;
        bool operator==(const Shown&) const = default;
    };
    std::optional<Shown> shown_; // the last picture, while training

    struct Picture {
        glm::uvec2 size;
        std::vector<uint32_t> pixels;
    };
    std::map<std::string, Picture> pictures_;
    std::unique_ptr<splat::LiveTraining> training_;
    std::vector<std::unique_ptr<splat::LiveTraining>> stopping_; // until the GPU has answered
    std::vector<uint8_t> made_;
    bool paused_ = false;

    std::string error_;
    size_t fileBytes_ = 0, plainBytes_ = 0;

    core::PerspectiveCamera camera_{{0, 0, 1}, {0, 0, 0}, kUp};
    core::OrbitalControls orbit_{0.005f, 0.1f, {0, 0, 0}, kUp};

    std::unique_ptr<rhi::Texture> color_;
    std::vector<std::unique_ptr<rhi::Texture>> retired_;
    glm::uvec2 viewport_{1, 1}, pendingViewport_{1, 1};
    float dt_ = 0;
};

SplatApp* theApp = nullptr;

} // namespace

#ifdef __EMSCRIPTEN__
extern "C" { // for web/make.js
EMSCRIPTEN_KEEPALIVE void splat_picture(const char* name, uint32_t width, uint32_t height, const uint32_t* pixels) {
    theApp->addPicture(name, {width, height}, pixels);
}
EMSCRIPTEN_KEEPALIVE void splat_pause(int paused) { theApp->pause(paused != 0); }
EMSCRIPTEN_KEEPALIVE void splat_train(const char* folder, int steps, uint32_t gaussians, int shDegree, float half) {
    splat::Training training;
    training.steps = steps;
    training.gaussians = gaussians;
    training.shDegree = shDegree;
    training.half = half;
    theApp->train(folder, training);
}
EMSCRIPTEN_KEEPALIVE int splat_steps() { return theApp->training() ? theApp->training()->steps() : 0; }
EMSCRIPTEN_KEEPALIVE int splat_finished() { return theApp->training() && theApp->training()->finished(); }
EMSCRIPTEN_KEEPALIVE uint32_t splat_count() { return theApp->training() ? theApp->training()->count() : 0; }
EMSCRIPTEN_KEEPALIVE void splat_measure() {
    if (theApp->training()) theApp->training()->measure();
}
EMSCRIPTEN_KEEPALIVE double splat_measured(int part) {
    return theApp->training() ? theApp->training()->secondsUpTo(splat::Trainer::Part(part)) : 0;
}
EMSCRIPTEN_KEEPALIVE void splat_finish_now() {
    if (theApp->training()) theApp->training()->finishNow();
}
EMSCRIPTEN_KEEPALIVE void splat_cancel() { theApp->stopTraining(); }
EMSCRIPTEN_KEEPALIVE const uint8_t* splat_file() { return theApp->made().data(); }
EMSCRIPTEN_KEEPALIVE size_t splat_file_size() { return theApp->made().size(); }
EMSCRIPTEN_KEEPALIVE size_t splat_plain_size() { return theApp->plainSize(); }
}
#endif

int main(int argc, char** argv) { // splat [file.spz]
    platform::AppConfig config;
    config.title = "splat";
    config.width = 1600;
    config.height = 900;
    auto splats = std::make_unique<SplatApp>(argc > 1 ? argv[1] : kSample);
    theApp = splats.get();
    return platform::run(config, std::move(splats));
}
