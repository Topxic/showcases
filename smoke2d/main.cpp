// 2D grid-based smoke simulation: the 3D solver (../smoke3d) with the z axis removed, rendered as
// a full-screen quad. Same pass structure, ping-pong bind groups and dynamic-offset iterations.
#include "FragmentSolver.h"
#include "Level.h"
#include "Panels.h"

#include "plr/core/PropertySystem.h"
#include "plr/platform/App.h"
#include "plr/rhi/Device.h"
#include "plr/shader/ReloadablePipeline.h"
#include "plr/ui/Gui.h"

#include <imgui.h>

#include <cstdio>
#include <cstring>
#include <filesystem>

using namespace plr;

namespace {

constexpr glm::uvec2 kWorkgroup{16, 16}; // 256 invocations (WebGPU default limit)

// Binding layout, mirrored in shaders/smokeHeader.glsl.
enum Binding : uint32_t {
    kParams = 0,
    kIteration = 1,
    kObstacles = 2,
    kVelocity = 3,
    kNextVelocity = 4,
    kPermeability = 5,
    kPressure = 6,
    kSmoke = 7,
    kNextSmoke = 8,
};

struct FieldSizes {
    uint64_t velocityFloats, scalarFloats;
};

FieldSizes fieldSizes(glm::ivec2 r) {
    return {uint64_t(r.x + 1) * r.y + uint64_t(r.x) * (r.y + 1), uint64_t(r.x) * r.y};
}

class Smoke2DApp final : public platform::App {
public:
    void onInit(rhi::Device& device) override {
        device_ = &device;
        properties_ = core::PropertySystem::fromJsonFile(SHOWCASE_DIR "/config/smokeProperties2d.json");
        quality_.init(device, SHOWCASE_DIR "/config/quality.json", {&properties_});

        const std::vector<std::filesystem::path> includes{SHOWCASE_DIR "/shaders"};
        const std::string shaders = SHOWCASE_DIR "/shaders/";

        // WebGPU does not allow read-write storage in the fragment stage: separate layouts over
        // the same buffers, read-only for rendering.
        using S = rhi::ShaderStage;
        using T = rhi::BindingType;
        if (!device.features().compute) {
            initFragmentSolver(shaders);
            return;
        }
        computeLayout_ = device.createBindGroupLayout(
            {{{kParams, T::UniformBuffer, S::Compute, false},
              {kIteration, T::UniformBuffer, S::Compute, true},
              {kObstacles, T::UniformBuffer, S::Compute, false},
              {kVelocity, T::StorageBuffer, S::Compute, false},
              {kNextVelocity, T::StorageBuffer, S::Compute, false},
              {kPermeability, T::StorageBuffer, S::Compute, false},
              {kPressure, T::StorageBuffer, S::Compute, false},
              {kSmoke, T::StorageBuffer, S::Compute, false},
              {kNextSmoke, T::StorageBuffer, S::Compute, false}}});
        renderLayout_ = device.createBindGroupLayout(
            {{{kParams, T::UniformBuffer, S::Fragment, false},
              {kObstacles, T::UniformBuffer, S::Fragment, false},
              {kVelocity, T::ReadOnlyStorageBuffer, S::Fragment, false},
              {kNextVelocity, T::ReadOnlyStorageBuffer, S::Fragment, false},
              {kPermeability, T::ReadOnlyStorageBuffer, S::Fragment, false},
              {kPressure, T::ReadOnlyStorageBuffer, S::Fragment, false},
              {kSmoke, T::ReadOnlyStorageBuffer, S::Fragment, false},
              {kNextSmoke, T::ReadOnlyStorageBuffer, S::Fragment, false}}});

        auto compute = [&](const char* name) {
            return std::make_unique<shader::ReloadableComputePipeline>(
                device, shaders + name, includes, std::vector<rhi::BindGroupLayout*>{computeLayout_.get()});
        };
        applyGravity_ = compute("applyGravity.comp");
        forceIncompressibility_ = compute("forceIncompressibility.comp");
        extrapolate_ = compute("extrapolate.comp");
        advectVelocities_ = compute("advectVelocities.comp");
        advectSmoke_ = compute("advectSmoke.comp");

        rhi::RenderPipelineDesc rp;
        rp.bindGroupLayouts = {renderLayout_.get()};
        rp.colorFormats = {rhi::Format::RGBA8Unorm};
        render_ = std::make_unique<shader::ReloadableRenderPipeline>(
            device, shaders + "quad.vert", shaders + "quad.frag", includes, rp);

        for (const auto& b : applyGravity_->blocks())
            if (b.set == 0 && b.binding == kParams) paramsBlock_ = b;
        finishInit();
    }

    void onGui() override {
        showcase::performancePanel(dt_, quality_);
        levelPanel({10, 170}, {310, 500});
        ui::propertyPanel("Smoke", properties_, {10, 170}, {310, 500});
        const glm::uvec2 size = ui::beginSceneViewport("Scene", *color_);
        if (size.x > 0 && size.y > 0) {
            pendingViewport_ = quality_.renderSize(size);
            placePicture(size);
            pointAtObstacles();
        }
        ui::endSceneViewport();
    }

    void onUpdate(float dt, const platform::InputState& input) override {
        dt_ = dt;
        dragWithFinger({input.touchDragX(), input.touchDragY()});
        level::step(obstacles_, properties_.get<float>("simDeltaTime"), held_, heldAt_);
        retired_.clear(); // ImGui has finished with last frame's textures

        if (fragmentSolver_) {
            fragmentSolver_->update();
        } else {
            applyGravity_->update();
            forceIncompressibility_->update();
            extrapolate_->update();
            advectVelocities_->update();
            advectSmoke_->update();
        }
        render_->update();

        if (pendingViewport_ != viewport_) resizeViewport(pendingViewport_);

        const glm::ivec3 wanted = properties_.get<glm::ivec3>("gridResolution");
        if (wanted != res_) {
            const glm::ivec3 clamped = clampedResolution(wanted);
            if (clamped != wanted) properties_.set<glm::ivec3>("gridResolution", clamped);
            if (clamped != res_) buildGrid(clamped);
        }
    }

    void onRender() override {
        writeUniforms();

        const glm::uvec2 groups = (glm::uvec2(res_.x, res_.y) + kWorkgroup) / kWorkgroup; // res + 1
        const int totalIterations = properties_.get<int>("totalIterations");

        auto encoder = device_->createCommandEncoder();
        if (fragmentSolver_) {
            fragmentSolver_->step(*encoder, 2 * totalIterations);
        } else {
            auto pass = encoder->beginComputePass();
            auto bind = [&](int vel, int smoke, uint32_t iteration) {
                const uint32_t offset = uint32_t(iteration * iterationStride_);
                pass->setBindGroup(0, *computeGroups_[vel][smoke], std::span(&offset, 1));
            };
            pass->setPipeline(applyGravity_->pipeline());
            bind(vel_, smoke_, 0);
            pass->dispatch(groups.x, groups.y);

            pass->setPipeline(forceIncompressibility_->pipeline());
            for (int i = 0; i < 2 * totalIterations; ++i) {
                bind(vel_, smoke_, i);
                pass->dispatch(groups.x, groups.y);
            }

            pass->setPipeline(extrapolate_->pipeline());
            bind(vel_, smoke_, 0);
            pass->dispatch(groups.x, groups.y);

            pass->setPipeline(advectVelocities_->pipeline());
            bind(vel_, smoke_, 0);
            pass->dispatch(groups.x, groups.y);
            vel_ ^= 1;

            pass->setPipeline(advectSmoke_->pipeline());
            bind(vel_, smoke_, 0);
            pass->dispatch(groups.x, groups.y);
            smoke_ ^= 1;
            pass->end();
        }
        {
            rhi::RenderPassDesc desc;
            desc.colorAttachments = {{color_.get(), rhi::LoadOp::Clear, {0.11f, 0.11f, 0.11f, 1.f}}};
            auto pass = encoder->beginRenderPass(desc);
            pass->setPipeline(render_->pipeline());
            if (fragmentSolver_) {
                const uint32_t offset = 0;
                pass->setBindGroup(0, fragmentSolver_->fields(), std::span(&offset, 1));
            } else {
                pass->setBindGroup(0, *renderGroups_[vel_][smoke_]);
            }
            pass->draw(3);
            pass->end();
        }
        device_->submit(*encoder);
    }

private:
    /// The choice of the level, at the top of the panel "Smoke".
    void levelPanel(glm::vec2 pos, glm::vec2 size) {
        if (ui::beginPanel("Smoke", pos, size)) {
            ImGui::AlignTextToFramePadding();
            ImGui::TextUnformatted("Level");
            for (size_t i = 0; i < level::levels().size(); ++i) {
                ImGui::SameLine();
                if (ImGui::RadioButton(level::levels()[i].name, level_ == i)) startLevel(i);
            }
            if (ImGui::Button("Put obstacles back")) placeObstacles();
            ImGui::Separator();
        }
        ui::endPanel();
    }

    void startLevel(size_t i) {
        level_ = i;
        placeObstacles();
        properties_.set<bool>("reset", true);
    }

    void placeObstacles() {
        obstacles_ = level::levels()[level_].obstacles;
        held_ = -1;
    }

    /// Where a position on the screen is in the level: the picture in display.glsl the other way round.
    glm::vec2 levelPosition(glm::vec2 screen) const {
        const glm::vec2 inPicture = ((screen - sceneMin_) / sceneSize_ - 0.5f) / pictureSize_;
        const glm::vec2 at = upright_ ? glm::vec2(-inPicture.y, inPicture.x) : inPicture;
        return at * glm::vec2(res_.x, res_.y) * (512.f / float(res_.y));
    }

    /// Highlights the obstacle under the pointer and moves it with the left button. A finger only
    /// points here when it goes down; dragWithFinger does the rest. Call right after the scene image.
    void pointAtObstacles() {
        const ImVec2 min = ImGui::GetItemRectMin(), size = ImGui::GetItemRectSize();
        sceneMin_ = {min.x, min.y};
        sceneSize_ = {size.x, size.y};
        const ImGuiIO& io = ImGui::GetIO();
        const bool touch = io.MouseSource == ImGuiMouseSource_TouchScreen;
        int hovered = -1;
        if (ImGui::IsMousePosValid() && !showcase::deterministicRun()) {
            const glm::vec2 pointer{io.MousePos.x, io.MousePos.y};
            if (!mouseDrag_ && ImGui::IsWindowHovered()) {
                const float margin = touch ? 22.f : 4.f; // pixels
                hovered = level::find(obstacles_, levelPosition(pointer),
                                      margin * glm::length(levelPosition({1, 0}) - levelPosition({0, 0})));
            }
            if (touch) { // a finger went down
                held_ = -1;
                touched_ = hovered;
                fingerAt_ = pointer;
            } else if (mouseDrag_ || hovered >= 0) {
                // A button over the scene, else ImGui would drag the scene window.
                ImGui::SetCursorScreenPos(min);
                ImGui::InvisibleButton("obstacle", size);
                if (ImGui::IsItemActivated()) hold(hovered, pointer);
                mouseDrag_ = ImGui::IsItemActive() && held_ >= 0;
                if (mouseDrag_) dragTo(pointer);
                ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
            }
        }
        if (!touch) {
            touched_ = -1;
            if (!mouseDrag_) held_ = -1;
        }
        for (size_t i = 0; i < obstacles_.size(); ++i) {
            const bool on = int(i) == held_ || (held_ < 0 && int(i) == hovered);
            float& highlight = obstacles_[i].highlight;
            highlight = glm::mix(highlight, on ? 1.f : 0.f, 1.f - std::exp(-12.f * dt_));
        }
    }

    /// The finger that went down on an obstacle moves it. `drag` is its movement in this frame.
    void dragWithFinger(glm::vec2 drag) {
        if (touched_ < 0) return;
        fingerIdle_ = drag == glm::vec2(0) ? fingerIdle_ + dt_ : 0;
        if (drag != glm::vec2(0)) {
            if (held_ < 0) hold(touched_, fingerAt_);
            fingerAt_ += drag;
            dragTo(fingerAt_);
        } else if (fingerIdle_ > 0.3f) {
            held_ = -1; // lifted, or resting until the next movement
        }
    }

    void hold(int obstacle, glm::vec2 pointer) {
        held_ = obstacle;
        grip_ = obstacles_[size_t(obstacle)].position - levelPosition(pointer);
        heldAt_ = obstacles_[size_t(obstacle)].position;
    }

    void dragTo(glm::vec2 pointer) {
        const glm::vec2 edge = 256.f * glm::vec2(float(res_.x) / float(res_.y), 1);
        heldAt_ = glm::clamp(levelPosition(pointer) + grip_, -edge, edge);
    }

    /// The grid is wide and keeps its shape. In an upright scene it stands upright too, with the smoke
    /// rising from the bottom. On a phone it does not turn when the open settings leave a scene of
    /// another shape.
    void placePicture(glm::vec2 scene) {
        const ImVec2 screen = ImGui::GetIO().DisplaySize;
        upright_ = ui::compact() ? screen.y > screen.x : scene.y > scene.x;
        const float grid = upright_ ? float(res_.y) / res_.x : float(res_.x) / res_.y;
        const float ratio = scene.x / scene.y / grid;
        pictureSize_ = ratio > 1 ? glm::vec2(1 / ratio, 1) : glm::vec2(1, ratio);
    }

    /// Without compute shaders and storage buffers (WebGL 2): see FragmentSolver.h.
    void initFragmentSolver(const std::string& shaders) {
        fragmentSolver_ = std::make_unique<FragmentSolver>(*device_, shaders);
        render_ = showcase::fragmentPipeline(*device_, shaders, "webgl/quad.frag", fragmentSolver_->layout(),
                                             rhi::Format::RGBA8Unorm);
        for (const auto& b : fragmentSolver_->blocks())
            if (b.set == 0 && b.binding == kParams) paramsBlock_ = b;
        finishInit();
    }

    void finishInit() {
        if (paramsBlock_.size == 0) throw std::runtime_error("SmokeParams block not found");
        iterationStride_ = rhi::alignUp(16, device_->limits().minUniformBufferOffsetAlignment);
        paramsBuffer_ = device_->createBuffer(
            {paramsBlock_.alignedSize(), rhi::BufferUsage::Uniform | rhi::BufferUsage::CopyDst, "params"});

        obstaclesBuffer_ = device_->createBuffer(
            {sizeof(level::Block), rhi::BufferUsage::Uniform | rhi::BufferUsage::CopyDst, "obstacles"});
        placeObstacles();
        ui::setSceneHint("Drag the obstacles through the smoke", "Drag the obstacles through the smoke");

        resizeViewport({1024, 576});
        buildGrid(clampedResolution(properties_.get<glm::ivec3>("gridResolution")));
    }

    glm::ivec3 clampedResolution(glm::ivec3 r) const {
        r = glm::max(r, glm::ivec3(1));
        r.z = 1; // the 2D solver ignores z
        if (fragmentSolver_) // the flow texture has one texel more
            return glm::min(r, glm::ivec3(int(device_->limits().maxTextureDimension2D) - 1));
        const uint64_t limitFloats = device_->limits().maxStorageBufferBindingSize / sizeof(float);
        if (fieldSizes({r.x, r.y}).velocityFloats <= limitFloats) return r;
        std::fprintf(stderr, "[smoke2d] %dx%d exceeds the device's storage buffer limit\n", r.x, r.y);
        return res_.x > 0 ? res_ : glm::ivec3(128, 128, 1);
    }

    void fill(rhi::Buffer& buffer, uint64_t floats, float value) {
        std::vector<float> data(floats, value);
        device_->writeBuffer(buffer, 0, std::as_bytes(std::span(data)));
    }

    void buildGrid(glm::ivec3 res) {
        res_ = res;
        // One 256-byte slot per red-black pass, sized for the property's maximum.
        int maxIterations = 100;
        for (const auto& p : properties_.all())
            if (p.name == "totalIterations" && p.max) maxIterations = int(*p.max);
        const uint64_t slots = 2 * uint64_t(maxIterations);
        iterationBuffer_ = device_->createBuffer(
            {slots * iterationStride_, rhi::BufferUsage::Uniform | rhi::BufferUsage::CopyDst, "iteration"});
        std::vector<std::byte> bytes(slots * iterationStride_);
        for (uint64_t i = 0; i < slots; ++i) {
            const int32_t v = int32_t(i);
            std::memcpy(bytes.data() + i * iterationStride_, &v, 4);
        }
        device_->writeBuffer(*iterationBuffer_, 0, bytes);

        if (fragmentSolver_)
            fragmentSolver_->build(glm::uvec2(res), *paramsBuffer_, paramsBlock_.alignedSize(), *iterationBuffer_,
                                   uint32_t(iterationStride_), *obstaclesBuffer_, sizeof(level::Block));
        else
            createFields();
        properties_.set<bool>("reset", true); // initialise the fields on the first frame
    }

    /// The fields as storage buffers, and the bind groups for each combination of current and next.
    void createFields() {
        const auto sizes = fieldSizes({res_.x, res_.y});
        constexpr auto storage = rhi::BufferUsage::Storage | rhi::BufferUsage::CopyDst;
        auto make = [&](uint64_t floats, float value, const char* label) {
            auto b = device_->createBuffer({floats * sizeof(float), storage, label});
            fill(*b, floats, value);
            return b;
        };
        velocity_[0] = make(sizes.velocityFloats, 0.f, "velocity A");
        velocity_[1] = make(sizes.velocityFloats, 0.f, "velocity B");
        permeability_ = make(sizes.scalarFloats, 1.f, "permeability");
        pressure_ = make(sizes.scalarFloats, 1.f, "pressure");
        smoke_buf_[0] = make(sizes.scalarFloats, 1.f, "smoke A");
        smoke_buf_[1] = make(sizes.scalarFloats, 1.f, "smoke B");

        const uint64_t paramsSize = paramsBlock_.alignedSize();
        for (int v = 0; v < 2; ++v) {
            for (int s = 0; s < 2; ++s) {
                const std::vector<rhi::BindGroupEntry> storage = {
                    {kVelocity, velocity_[v].get(), 0, 0},
                    {kNextVelocity, velocity_[v ^ 1].get(), 0, 0},
                    {kPermeability, permeability_.get(), 0, 0},
                    {kPressure, pressure_.get(), 0, 0},
                    {kSmoke, smoke_buf_[s].get(), 0, 0},
                    {kNextSmoke, smoke_buf_[s ^ 1].get(), 0, 0},
                };
                rhi::BindGroupDesc compute;
                compute.layout = computeLayout_.get();
                compute.entries = {{kParams, paramsBuffer_.get(), 0, paramsSize},
                                   {kIteration, iterationBuffer_.get(), 0, 16},
                                   {kObstacles, obstaclesBuffer_.get(), 0, sizeof(level::Block)}};
                compute.entries.insert(compute.entries.end(), storage.begin(), storage.end());
                computeGroups_[v][s] = device_->createBindGroup(compute);

                rhi::BindGroupDesc render;
                render.layout = renderLayout_.get();
                render.entries = {{kParams, paramsBuffer_.get(), 0, paramsSize},
                                  {kObstacles, obstaclesBuffer_.get(), 0, sizeof(level::Block)}};
                render.entries.insert(render.entries.end(), storage.begin(), storage.end());
                renderGroups_[v][s] = device_->createBindGroup(render);
            }
        }
        vel_ = smoke_ = 0;
    }

    void writeUniforms() {
        std::vector<std::byte> block(paramsBlock_.size);
        core::PropertySystem sent = properties_; // with what is not a setting
        sent.add({"upright", upright_, upright_, {}, {}});
        sent.add({"pictureSize", pictureSize_, pictureSize_, {}, {}});
        for (const auto& problem : sent.writeToBlock(paramsBlock_, block)) warnOnce(problem);
        device_->writeBuffer(*paramsBuffer_, 0, block);
        const level::Block obstacles = level::shaderBlock(obstacles_);
        device_->writeBuffer(*obstaclesBuffer_, 0, std::as_bytes(std::span(&obstacles, 1)));
        if (properties_.get<bool>("reset")) properties_.set<bool>("reset", false); // button
    }

    void resizeViewport(glm::uvec2 size) {
        if (color_) retired_.push_back(std::move(color_));
        rhi::TextureDesc td;
        td.width = size.x;
        td.height = size.y;
        td.format = rhi::Format::RGBA8Unorm;
        td.usage = rhi::TextureUsage::RenderTarget | rhi::TextureUsage::Sampled;
        td.label = "scene color";
        color_ = device_->createTexture(td);
        viewport_ = pendingViewport_ = size;
    }

    void warnOnce(const std::string& message) {
        if (message == lastWarning_) return;
        lastWarning_ = message;
        std::fprintf(stderr, "[smoke2d] %s\n", message.c_str());
    }

    rhi::Device* device_ = nullptr;
    core::PropertySystem properties_;
    showcase::QualityControl quality_;
    shader::BlockInfo paramsBlock_;
    uint64_t iterationStride_ = 256;

    std::unique_ptr<rhi::BindGroupLayout> computeLayout_, renderLayout_;
    std::unique_ptr<shader::ReloadableComputePipeline> applyGravity_, forceIncompressibility_,
        extrapolate_, advectVelocities_, advectSmoke_;
    std::unique_ptr<shader::ReloadableRenderPipeline> render_;
    std::unique_ptr<FragmentSolver> fragmentSolver_; // instead of the compute pipelines and buffers

    glm::ivec3 res_{0};
    std::unique_ptr<rhi::Buffer> velocity_[2], smoke_buf_[2], permeability_, pressure_;
    std::unique_ptr<rhi::Buffer> paramsBuffer_, iterationBuffer_, obstaclesBuffer_;
    std::unique_ptr<rhi::BindGroup> computeGroups_[2][2], renderGroups_[2][2];
    int vel_ = 0, smoke_ = 0;

    std::unique_ptr<rhi::Texture> color_;
    std::vector<std::unique_ptr<rhi::Texture>> retired_;
    glm::uvec2 viewport_{1, 1}, pendingViewport_{1, 1};
    bool upright_ = false;
    glm::vec2 pictureSize_{1};
    glm::vec2 sceneMin_{0}, sceneSize_{1}; // the scene image on the screen

    size_t level_ = 0;
    std::vector<level::Obstacle> obstacles_;
    int held_ = -1;             // the obstacle that is being moved, or -1
    glm::vec2 heldAt_{0};       // where it is to be
    glm::vec2 grip_{0};         // from the pointer to its centre
    bool mouseDrag_ = false;
    int touched_ = -1;          // the obstacle on which the finger went down, or -1
    glm::vec2 fingerAt_{0};     // pixels
    float fingerIdle_ = 0;      // seconds since the finger moved
    float dt_ = 0;
    std::string lastWarning_;
};

} // namespace

int main() {
    platform::AppConfig config;
    config.title = "smoke2d";
    config.width = 1600;
    config.height = 900;
    config.captureWheel = false; // nothing to zoom, so the wheel scrolls the page around the demo
    return platform::run(config, std::make_unique<Smoke2DApp>());
}
