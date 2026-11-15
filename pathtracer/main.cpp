// SDF path tracer: ray-marched scene (planes, boxes, spheres) with diffuse/glossy reflection,
// refraction (Schlick Fresnel), depth of field and progressive accumulation. The image resolution
// follows the scene window and "Save picture" uses asynchronous readback. Objects are selected
// in the "Objects" panel and moved, rotated and scaled with a transform gizmo in the scene.
#include "CameraPanel.h"
#include "Panels.h"

#include "plr/core/Camera.h"
#include "plr/core/Controls.h"
#include "plr/core/PropertySystem.h"
#include "plr/platform/App.h"
#include "plr/rhi/Device.h"
#include "plr/shader/ReloadablePipeline.h"
#include "plr/ui/Gui.h"

#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <imgui.h>
#include <stb_image_write.h>

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#endif

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

using namespace plr;

namespace {

constexpr glm::uvec2 kWorkgroup{16, 16}; // matches calculateScene.comp (256 invocations)

enum Binding : uint32_t { kParams = 0, kFrame = 1, kImage = 2, kObjects = 3 };

// The ray generation in pathtracer.comp spans ndc -1..1 vertically along the camera's up axis,
// i.e. a 90 degree vertical field of view, with world up fixed to +Y. The gizmo must use the
// same view and projection to line up with the image.
constexpr float kShaderFovYDeg = 90.f;
constexpr glm::vec3 kShaderWorldUp{0, 1, 0};

// Must match SDF_* and the material table in pathtracer.comp.
enum class SdfType : int32_t { Plane = 0, Box = 1, RoundedBox = 2, Sphere = 3 };
enum Material : int32_t {
    kRedLight, kGreenLight, kBlueLight, kPlaneMat, kDiffuse, kGlossy, kGlass, kWhiteLight
};

struct SdfObject {
    std::string name;
    SdfType type;
    glm::vec4 params; // see SdfObject in pathtracer.comp
    int32_t material;
    glm::mat4 initialModel;
    glm::mat4 model = initialModel;
};

// std430 layout of SdfObject in pathtracer.comp.
struct GpuSdfObject {
    glm::mat4 invModel;
    glm::vec4 params;
    int32_t type;
    int32_t material;
    float distScale;
    float pad;
};
static_assert(sizeof(GpuSdfObject) == 96);

glm::mat4 translation(glm::vec3 t) { return glm::translate(glm::mat4(1.f), t); }

std::vector<SdfObject> defaultScene() {
    return {
        {"Ground plane", SdfType::Plane, {}, kPlaneMat, translation({0, -1.2f, 0})},
        {"Blue light", SdfType::Box, {1, 0.01f, 1, 0}, kBlueLight, translation({0, 3, 3})},
        {"White light", SdfType::Box, {1, 0.01f, 1, 0}, kWhiteLight, translation({0, 10, 0})},
        {"Platform", SdfType::Box, {3, 0.1f, 3, 0}, kDiffuse, translation({0, 0.2f, 0})},
        {"Glass block", SdfType::RoundedBox, {1, 0.5f, 1, 0.1f}, kGlass, translation({0, 2, 0})},
        {"Sphere right", SdfType::Sphere, {0.7f, 0, 0, 0}, kGlossy, translation({3.5f, 1.5f, -2})},
        {"Sphere left", SdfType::Sphere, {0.7f, 0, 0, 0}, kGlossy, translation({-3.5f, 1.5f, -2})},
    };
}

class PathTracerApp final : public platform::App {
public:
    void onInit(rhi::Device& device) override {
        device_ = &device;
        properties_ = core::PropertySystem::fromJsonFile(SHOWCASE_DIR "/config/pathtracerProperties.json");
        frame_ = core::PropertySystem(std::vector<core::Property>{
            {"imageResolution", glm::vec2(1), glm::vec2(1), {}, {}},
            {"time", 0.f, 0.f, {}, {}},
            {"cameraPosition", glm::vec3(0), glm::vec3(0), {}, {}},
            {"cameraDirection", glm::vec3(0, 0, 1), glm::vec3(0, 0, 1), {}, {}},
            {"frameCounter", 0, 0, {}, {}},
            {"update", false, false, {}, {}},
            {"objectCount", 0, 0, {}, {}},
        });

        const std::vector<std::filesystem::path> includes{SHOWCASE_DIR "/shaders"};
        const std::string shaders = SHOWCASE_DIR "/shaders/";

        // WebGPU does not allow read-write storage in the fragment stage: the display pass sees
        // the accumulation image through a read-only layout.
        using S = rhi::ShaderStage;
        using T = rhi::BindingType;
        computeLayout_ = device.createBindGroupLayout(
            {{{kParams, T::UniformBuffer, S::Compute, false},
              {kFrame, T::UniformBuffer, S::Compute, false},
              {kImage, T::StorageBuffer, S::Compute, false},
              {kObjects, T::ReadOnlyStorageBuffer, S::Compute, false}}});
        renderLayout_ = device.createBindGroupLayout(
            {{{kFrame, T::UniformBuffer, S::Fragment, false},
              {kImage, T::ReadOnlyStorageBuffer, S::Fragment, false}}});

        calculate_ = std::make_unique<shader::ReloadableComputePipeline>(
            device, shaders + "pathtracer.comp", includes,
            std::vector<rhi::BindGroupLayout*>{computeLayout_.get()});
        rhi::RenderPipelineDesc rp;
        rp.bindGroupLayouts = {renderLayout_.get()};
        rp.colorFormats = {rhi::Format::RGBA8Unorm};
        render_ = std::make_unique<shader::ReloadableRenderPipeline>(
            device, shaders + "screenquad.vert", shaders + "screenquad.frag", includes, rp);

        for (const auto& b : calculate_->blocks()) {
            if (b.set == 0 && b.binding == kParams) paramsBlock_ = b;
            if (b.set == 0 && b.binding == kFrame) frameBlock_ = b;
        }
        if (!paramsBlock_.size || !frameBlock_.size) throw std::runtime_error("uniform blocks not found");
        paramsBuffer_ = uniform(paramsBlock_.size, "params");
        frameBuffer_ = uniform(frameBlock_.size, "frame");
        objectsBuffer_ = device.createBuffer({objects_.size() * sizeof(GpuSdfObject),
                                              rhi::BufferUsage::Storage | rhi::BufferUsage::CopyDst,
                                              "scene objects"});

        orbit_.setRadiusLimits(1.f, 10.f);
        resizeImage({1024, 576});
    }

    void onGui() override {
        showcase::fpsPanel(dt_);
        ui::propertyPanel("Pathtracer params", properties_, {10, 170}, {310, 250});
        if (cameraPanel_.show(camera_)) cameraPanel_.syncControls(camera_, orbit_, free_);
        objectsPanel();

        const glm::uvec2 size = ui::beginSceneViewport("Scene", *color_);
        if (size.x > 0 && size.y > 0) {
            pendingSize_ = size;
            if (selected_ >= 0) {
                SdfObject& object = objects_[size_t(selected_)];
                const glm::mat4 view = glm::lookAt(camera_.eye(), camera_.center(), kShaderWorldUp);
                const glm::mat4 projection = glm::perspective(
                    glm::radians(kShaderFovYDeg), float(size_.x) / float(size_.y), 0.01f, 1000.f);
                const glm::mat4 before = object.model;
                if (ui::gizmo(view, projection, object.model, gizmoOp_, gizmoSpace_,
                              snapEnabled_ ? snapValues() : nullptr, selected_)) {
                    // A collapsed axis has no inverse; keep the last usable transform.
                    if (std::abs(glm::determinant(object.model)) < 1e-9f) object.model = before;
                    update_ = true;
                }
            }
        }
        ui::endSceneViewport();
    }

    void onUpdate(float dt, const platform::InputState& input) override {
        dt_ = dt;
        retired_.clear(); // ImGui has finished with last frame's textures

        // Buttons are consumed here
        if (properties_.get<bool>("reset")) {
            properties_.set<bool>("reset", false);
            reset();
        }

        if (properties_.get<bool>("savePicture")) {
            properties_.set<bool>("savePicture", false);
            savePicture();
        }

        // The camera is frozen while accumulating, as before
        if (input.wasPressed(platform::Key::F2)) 
            useOrbit_ = !useOrbit_;
        const glm::vec3 eye = camera_.eye(), center = camera_.center();
        if (useOrbit_) 
            orbit_.update(camera_, input, dt);
        else 
            free_.update(camera_, input, dt);
        if (camera_.eye() != eye || camera_.center() != center) 
            update_ = true;

        const bool reloaded = calculate_->update() | render_->update();
        if (reloaded || update_) 
            reset();

        if (pendingSize_ != size_) 
            resizeImage(pendingSize_);
    }

    void onRender() override {
        std::vector<std::byte> params(paramsBlock_.size);
        for (const auto& p : properties_.writeToBlock(paramsBlock_, params)) warnOnce(p);
        device_->writeBuffer(*paramsBuffer_, 0, params);

        frame_.set<glm::vec2>("imageResolution", glm::vec2(size_));
        frame_.set<float>("time", time_());
        frame_.set<glm::vec3>("cameraPosition", camera_.eye());
        frame_.set<glm::vec3>("cameraDirection", glm::normalize(camera_.center() - camera_.eye()));
        frame_.set<int>("frameCounter", iteration_);
        frame_.set<bool>("update", update_);
        frame_.set<int>("objectCount", int(objects_.size()));
        std::vector<std::byte> frame(frameBlock_.size);
        for (const auto& p : frame_.writeToBlock(frameBlock_, frame)) warnOnce(p);
        device_->writeBuffer(*frameBuffer_, 0, frame);
        uploadObjects();

        auto encoder = device_->createCommandEncoder();
        {
            auto pass = encoder->beginComputePass();
            pass->setPipeline(calculate_->pipeline());
            pass->setBindGroup(0, *computeGroup_);
            auto tileSizeExponent = properties_.get<int>("tileSizeExponent");
            auto tileSize = static_cast<int>(glm::pow(2.0f, tileSizeExponent));
            const glm::uvec2 groups = (glm::uvec2(tileSize) + kWorkgroup - glm::uvec2(1)) / kWorkgroup;
            pass->dispatch(groups.x, groups.y);
            pass->end();
        }
        {
            rhi::RenderPassDesc desc;
            desc.colorAttachments = {{color_.get(), rhi::LoadOp::Clear, {0.f, 0.f, 0.f, 1.f}}};
            auto pass = encoder->beginRenderPass(desc);
            pass->setPipeline(render_->pipeline());
            pass->setBindGroup(0, *renderGroup_);
            pass->draw(3);
            pass->end();
        }
        device_->submit(*encoder);

        ++iteration_;
        update_ = false;
    }

private:
    /// Object list and gizmo settings. Clicking the selected object again deselects it.
    void objectsPanel() {
        ui::placeNextWindow({10, 430}, {310, 210});
        if (ImGui::Begin("Objects")) {
            const float rows = 5.5f;
            if (ImGui::BeginListBox("##objects",
                                    ImVec2(-1, rows * ImGui::GetTextLineHeightWithSpacing()))) {
                for (int i = 0; i < int(objects_.size()); ++i) {
                    ImGui::PushID(i);
                    if (ImGui::Selectable(objects_[size_t(i)].name.c_str(), selected_ == i))
                        selected_ = selected_ == i ? -1 : i;
                    ImGui::PopID();
                }
                ImGui::EndListBox();
            }
            auto opButton = [&](const char* label, ui::GizmoOp op) {
                if (ImGui::RadioButton(label, gizmoOp_ == op)) gizmoOp_ = op;
            };
            opButton("Move", ui::GizmoOp::Translate);
            ImGui::SameLine();
            opButton("Rotate", ui::GizmoOp::Rotate);
            ImGui::SameLine();
            opButton("Scale", ui::GizmoOp::Scale);
            ImGui::SameLine();
            opButton("All", ui::GizmoOp::Universal);
            bool local = gizmoSpace_ == ui::GizmoSpace::Local;
            if (ImGui::Checkbox("Local space", &local))
                gizmoSpace_ = local ? ui::GizmoSpace::Local : ui::GizmoSpace::World;
            ImGui::SameLine();
            ImGui::Checkbox("Snap", &snapEnabled_);
            ImGui::BeginDisabled(selected_ < 0);
            if (ImGui::Button("Reset transform")) {
                SdfObject& object = objects_[size_t(selected_)];
                object.model = object.initialModel;
                update_ = true;
            }
            ImGui::EndDisabled();
            ImGui::SameLine();
            if (ImGui::Button("Reset scene")) {
                for (auto& object : objects_) object.model = object.initialModel;
                update_ = true;
            }
        }
        ImGui::End();
    }

    /// Degrees for rotation, scene units / scale factor steps otherwise.
    const float* snapValues() {
        snap_ = glm::vec3(gizmoOp_ == ui::GizmoOp::Rotate ? 15.f : 0.25f);
        return glm::value_ptr(snap_);
    }

    void uploadObjects() {
        std::vector<GpuSdfObject> gpu;
        gpu.reserve(objects_.size());
        for (const auto& o : objects_) {
            const float minScale = std::min({glm::length(glm::vec3(o.model[0])),
                                             glm::length(glm::vec3(o.model[1])),
                                             glm::length(glm::vec3(o.model[2]))});
            gpu.push_back({glm::inverse(o.model), o.params, int32_t(o.type), o.material,
                           minScale, 0.f});
        }
        device_->writeBuffer(*objectsBuffer_, 0, std::as_bytes(std::span(gpu)));
    }

    float time_() const {
        return std::chrono::duration<float>(std::chrono::steady_clock::now() - start_).count();
    }

    std::unique_ptr<rhi::Buffer> uniform(uint64_t size, const char* label) {
        return device_->createBuffer({rhi::alignUp(size, 16),
                                      rhi::BufferUsage::Uniform | rhi::BufferUsage::CopyDst, label});
    }

    /// Clears the accumulation buffer and redraws the preview.
    void reset() {
        iteration_ = 0;
        update_ = true;
        std::vector<float> zeros(uint64_t(size_.x) * size_.y * 4, 0.f);
        device_->writeBuffer(*image_, 0, std::as_bytes(std::span(zeros)));
    }

    void resizeImage(glm::uvec2 size) {
        size_ = pendingSize_ = size;
        image_ = device_->createBuffer({uint64_t(size.x) * size.y * 4 * sizeof(float),
                                        rhi::BufferUsage::Storage | rhi::BufferUsage::CopyDst |
                                            rhi::BufferUsage::CopySrc,
                                        "accumulation image"});
        rhi::BindGroupDesc compute;
        compute.layout = computeLayout_.get();
        compute.entries = {{kParams, paramsBuffer_.get(), 0, paramsBlock_.alignedSize()},
                           {kFrame, frameBuffer_.get(), 0, frameBlock_.alignedSize()},
                           {kImage, image_.get(), 0, 0},
                           {kObjects, objectsBuffer_.get(), 0, 0}};
        computeGroup_ = device_->createBindGroup(compute);
        rhi::BindGroupDesc render;
        render.layout = renderLayout_.get();
        render.entries = {{kFrame, frameBuffer_.get(), 0, frameBlock_.alignedSize()},
                          {kImage, image_.get(), 0, 0}};
        renderGroup_ = device_->createBindGroup(render);

        if (color_) retired_.push_back(std::move(color_));
        rhi::TextureDesc td;
        td.width = size.x;
        td.height = size.y;
        td.format = rhi::Format::RGBA8Unorm;
        td.usage = rhi::TextureUsage::RenderTarget | rhi::TextureUsage::Sampled;
        td.label = "scene color";
        color_ = device_->createTexture(td);
        reset();
    }

    /// Asynchronous readback of the accumulation buffer, written as PNG when it arrives.
    void savePicture() {
        const glm::uvec2 size = size_;
        char name[64];
        const std::time_t now = std::time(nullptr);
        std::strftime(name, sizeof name, "pathtracer_%Y-%m-%d_%H-%M-%S.png", std::localtime(&now));
        const std::string file = name;
        std::printf("[pathtracer] saving %s ...\n", name);
        device_->readBufferAsync(
            *image_, 0, uint64_t(size.x) * size.y * 4 * sizeof(float),
            [size, file](std::span<const std::byte> bytes) {
                const auto* pixels = reinterpret_cast<const float*>(bytes.data());
                std::vector<unsigned char> rgb(uint64_t(size.x) * size.y * 3);
                for (uint64_t i = 0; i < uint64_t(size.x) * size.y; ++i)
                    for (int c = 0; c < 3; ++c)
                        rgb[3 * i + c] = static_cast<unsigned char>(
                            std::clamp(pixels[4 * i + c], 0.f, 1.f) * 255.f + 0.5f);
#ifdef __EMSCRIPTEN__
                // No file system in the browser: encode in memory and trigger a download.
                std::vector<unsigned char> png;
                const bool ok = stbi_write_png_to_func(
                                    [](void* ctx, void* data, int n) {
                                        auto* out = static_cast<std::vector<unsigned char>*>(ctx);
                                        out->insert(out->end(), static_cast<unsigned char*>(data),
                                                    static_cast<unsigned char*>(data) + n);
                                    },
                                    &png, int(size.x), int(size.y), 3, rgb.data(), int(size.x) * 3) != 0;
                if (ok) {
                    EM_ASM({
                        const bytes = HEAPU8.slice($0, $0 + $1);
                        const url = URL.createObjectURL(new Blob([bytes], {type : 'image/png'}));
                        const a = document.createElement('a');
                        a.href = url;
                        a.download = UTF8ToString($2);
                        a.click();
                        setTimeout(() => URL.revokeObjectURL(url), 1000);
                    }, png.data(), int(png.size()), file.c_str());
                }
#else
                const bool ok = stbi_write_png(file.c_str(), int(size.x), int(size.y), 3, rgb.data(),
                                               int(size.x) * 3) != 0;
#endif
                std::printf(ok ? "[pathtracer] saved %s\n" : "[pathtracer] failed to save %s\n",
                            file.c_str());
            });
    }

    void warnOnce(const std::string& message) {
        if (message == lastWarning_) return;
        lastWarning_ = message;
        std::fprintf(stderr, "[pathtracer] %s\n", message.c_str());
    }

    rhi::Device* device_ = nullptr;
    core::PropertySystem properties_, frame_;
    shader::BlockInfo paramsBlock_, frameBlock_;

    core::PerspectiveCamera camera_{{3.2f, 1.5f, 3.2f}, {0, 0, 0}, {0, 1, 0}};
    core::OrbitalControls orbit_{0.005f, 0.2f, {0, 0, 0}, {0, 1, 0}};
    core::FreeControls free_{0.005f, 0.8f, {0, 1, 0}};
    bool useOrbit_ = true;
    showcase::CameraPanel cameraPanel_;

    std::vector<SdfObject> objects_ = defaultScene();
    int selected_ = -1;
    ui::GizmoOp gizmoOp_ = ui::GizmoOp::Translate;
    ui::GizmoSpace gizmoSpace_ = ui::GizmoSpace::World;
    bool snapEnabled_ = false;
    glm::vec3 snap_{0.25f};

    std::unique_ptr<rhi::BindGroupLayout> computeLayout_, renderLayout_;
    std::unique_ptr<shader::ReloadableComputePipeline> calculate_;
    std::unique_ptr<shader::ReloadableRenderPipeline> render_;
    std::unique_ptr<rhi::Buffer> paramsBuffer_, frameBuffer_, image_, objectsBuffer_;
    std::unique_ptr<rhi::BindGroup> computeGroup_, renderGroup_;

    std::unique_ptr<rhi::Texture> color_;
    std::vector<std::unique_ptr<rhi::Texture>> retired_;
    glm::uvec2 size_{1, 1}, pendingSize_{1, 1};

    std::chrono::steady_clock::time_point start_ = std::chrono::steady_clock::now();
    int iteration_ = 0;
    bool update_ = true, wasCalculating_ = false;
    float dt_ = 0;
    std::string lastWarning_;
};

} // namespace

int main() {
    platform::AppConfig config;
    config.title = "pathtracer";
    config.width = 1600;
    config.height = 900;
    return platform::run(config, std::make_unique<PathTracerApp>());
}
