// SDF path tracer: ray-marched scene (planes, boxes, spheres) with diffuse/glossy reflection,
// refraction (Schlick Fresnel), depth of field and progressive accumulation. The image resolution
// follows the scene window and "Save picture" uses asynchronous readback. The scene list
// (config/scene.json) holds spheres, cubes and planes with a material each; objects are selected
// by clicking them in the scene and moved, rotated and scaled with a transform gizmo.
#include "CameraPanel.h"
#include "Panels.h"
#include "Scene.h"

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

constexpr const char* kSceneFile = SHOWCASE_DIR "/config/scene.json";

using pathtracer::GpuSdfObject;
using pathtracer::SceneObject;
using pathtracer::SdfType;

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
        loadSceneFile();

        orbit_.setRadiusLimits(1.f, 10.f);
        resizeImage({1024, 576});
    }

    void onGui() override {
        showcase::fpsPanel(dt_);
        ui::propertyPanel("Pathtracer params", properties_, {10, 170}, {310, 250});
        if (cameraPanel_.show(camera_)) cameraPanel_.syncControls(camera_, orbit_, free_);
        scenePanel();

        const glm::uvec2 size = ui::beginSceneViewport("Scene", *color_);
        if (size.x > 0 && size.y > 0) {
            pendingSize_ = size;
            const glm::mat4 view = glm::lookAt(camera_.eye(), camera_.center(), kShaderWorldUp);
            const glm::mat4 projection = glm::perspective(
                glm::radians(kShaderFovYDeg), float(size_.x) / float(size_.y), 0.01f, 1000.f);
            clickToSelect(view, projection); // before gizmo(): the image is still the last item
            if (selected_ >= 0) {
                SceneObject& object = objects_[size_t(selected_)];
                glm::mat4 model = object.model();
                // A collapsed axis has no inverse: setModel keeps the last usable transform.
                if (ui::gizmo(view, projection, model, gizmoOp_, gizmoSpace_,
                              snapEnabled_ ? snapValues() : nullptr, selected_) &&
                    object.setModel(model))
                    update_ = true;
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
        uploadObjects(); // may replace the buffer and the bind group
        std::vector<std::byte> frame(frameBlock_.size);
        for (const auto& p : frame_.writeToBlock(frameBlock_, frame)) warnOnce(p);
        device_->writeBuffer(*frameBuffer_, 0, frame);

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
    /// Scene list: gizmo settings, add / remove objects, and per object its shape, transform and
    /// material. Objects are selected by clicking them in the scene, not here; the selected one is
    /// highlighted and opened.
    void scenePanel() {
        ui::placeNextWindow({10, 430}, {310, 460});
        if (ImGui::Begin("Scene list")) {
            gizmoSettings();
            ImGui::SeparatorText("Add");
            addButton("Sphere", SdfType::Sphere);
            ImGui::SameLine();
            addButton("Cube", SdfType::Cube);
            ImGui::SameLine();
            addButton("Plane", SdfType::Plane);

            ImGui::SeparatorText("Objects");
            int remove = -1;
            for (int i = 0; i < int(objects_.size()); ++i) {
                ImGui::PushID(i);
                if (objectEditor(objects_[size_t(i)], i == selected_)) remove = i;
                ImGui::PopID();
            }
            openSelected_ = false;
            if (remove >= 0) removeObject(remove);

            ImGui::Separator();
#ifndef __EMSCRIPTEN__ // the web build's scene file lives in memory only
            if (ImGui::Button("Save scene")) {
                std::printf(pathtracer::saveScene(objects_, kSceneFile) ? "[pathtracer] saved %s\n"
                                                                     : "[pathtracer] cannot write %s\n",
                            kSceneFile);
            }
            ImGui::SameLine();
#endif
            if (ImGui::Button("Reload scene")) loadSceneFile();
        }
        ImGui::End();
    }

    void gizmoSettings() {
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
        ImGui::TextDisabled("Left click: select, Del: remove, Esc: deselect");
    }

    /// New objects appear at the point the camera looks at, selected.
    void addButton(const char* label, SdfType type) {
        if (!ImGui::Button(label)) return;
        SceneObject o = pathtracer::makeObject(type, label + std::string(" ") + std::to_string(++addedCount_));
        if (type != SdfType::Plane) o.position = camera_.center();
        objects_.push_back(std::move(o));
        select(int(objects_.size()) - 1);
        update_ = true;
    }

    /// One collapsible entry. Returns true when "Remove" was clicked.
    bool objectEditor(SceneObject& o, bool selected) {
        if (selected) {
            ImGui::PushStyleColor(ImGuiCol_Header, ImGui::GetStyleColorVec4(ImGuiCol_HeaderActive));
            if (openSelected_) ImGui::SetNextItemOpen(true);
        }
        const std::string label = o.name + "  (" + pathtracer::kTypeNames[size_t(o.type)] + ")###object";
        const bool open = ImGui::CollapsingHeader(label.c_str());
        if (selected) {
            ImGui::PopStyleColor();
            if (openSelected_) ImGui::SetScrollHereY();
        }
        if (!open) return false;

        bool changed = false;
        char name[64];
        std::snprintf(name, sizeof name, "%s", o.name.c_str());
        if (ImGui::InputText("Name", name, sizeof name)) o.name = name;

        switch (o.type) {
        case SdfType::Sphere:
            changed |= ImGui::DragFloat("Radius", &o.radius, 0.01f, 0.001f, 100.f);
            break;
        case SdfType::Cube:
            changed |= ImGui::DragFloat3("Half extents", &o.halfExtents.x, 0.01f, 0.001f, 100.f);
            changed |= ImGui::SliderFloat("Rounding", &o.rounding, 0.f,
                                          std::min({o.halfExtents.x, o.halfExtents.y, o.halfExtents.z}));
            break;
        case SdfType::Plane: break;
        }

        ImGui::SeparatorText("Transform");
        changed |= ImGui::DragFloat3("Position", &o.position.x, 0.01f);
        changed |= ImGui::DragFloat3("Rotation", &o.rotation.x, 0.5f, -360.f, 360.f, "%.1f deg");
        changed |= ImGui::DragFloat3("Scale", &o.scale.x, 0.01f, 0.001f, 100.f);

        ImGui::SeparatorText("Material");
        pathtracer::Material& m = o.material;
        changed |= ImGui::ColorEdit3("Color", &m.color.x);
        changed |= ImGui::SliderFloat("Roughness", &m.roughness, 0.f, 1.f);
        bool refractive = m.ior > 0.f;
        if (ImGui::Checkbox("Refractive", &refractive)) {
            m.ior = refractive ? 1.5f : 0.f;
            changed = true;
        }
        if (refractive) changed |= ImGui::SliderFloat("IOR", &m.ior, 1.f, 3.f);
        changed |= ImGui::ColorEdit3("Emission", &m.emissionColor.x);
        changed |= ImGui::DragFloat("Emission strength", &m.emissionStrength, 0.05f, 0.f, 100.f);
        changed |= ImGui::Checkbox("Checker pattern", &m.checker);

        const bool remove = ImGui::Button("Remove");
        ImGui::Spacing();
        if (changed) update_ = true;
        return remove;
    }

    /// Left click on the scene image (without dragging, and not on the gizmo) selects the object
    /// under the cursor; clicking empty space deselects. Del removes, Esc deselects.
    void clickToSelect(const glm::mat4& view, const glm::mat4& projection) {
        const bool hovered = ImGui::IsItemHovered();
        if (hovered && ImGui::IsMouseClicked(ImGuiMouseButton_Left))
            clickPending_ = !ui::gizmoCapturingMouse();
        if (clickPending_ && ImGui::IsMouseReleased(ImGuiMouseButton_Left)) {
            clickPending_ = false;
            const ImVec2 drag = ImGui::GetMouseDragDelta(ImGuiMouseButton_Left, 0.f);
            if (hovered && drag.x * drag.x + drag.y * drag.y < 16.f) {
                const ImVec2 min = ImGui::GetItemRectMin(), size = ImGui::GetItemRectSize();
                const ImVec2 mouse = ImGui::GetMousePos();
                const glm::vec2 ndc(2.f * (mouse.x - min.x) / size.x - 1.f,
                                    1.f - 2.f * (mouse.y - min.y) / size.y);
                const glm::mat4 inv = glm::inverse(projection * view);
                const glm::vec4 near = inv * glm::vec4(ndc, -1.f, 1.f), far = inv * glm::vec4(ndc, 1.f, 1.f);
                const glm::vec3 dir = glm::normalize(glm::vec3(far) / far.w - glm::vec3(near) / near.w);
                select(pathtracer::pick(objects_, camera_.eye(), dir,
                                        properties_.get<int>("maximalRayMarchingSteps"),
                                        properties_.get<float>("maximalRayMarchingDistance")));
            }
        }
        if (hovered && !ImGui::GetIO().WantTextInput) {
            if (ImGui::IsKeyPressed(ImGuiKey_Escape)) select(-1);
            if (ImGui::IsKeyPressed(ImGuiKey_Delete) && selected_ >= 0) removeObject(selected_);
        }
    }

    void select(int index) {
        selected_ = index;
        openSelected_ = index >= 0;
    }

    void removeObject(int index) {
        objects_.erase(objects_.begin() + index);
        if (selected_ == index) selected_ = -1;
        else if (selected_ > index) --selected_;
        update_ = true;
    }

    void loadSceneFile() {
        try {
            objects_ = pathtracer::loadScene(kSceneFile);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[pathtracer] cannot load scene: %s\n", e.what());
            return;
        }
        select(-1);
        update_ = true;
    }

    /// Degrees for rotation, scene units / scale factor steps otherwise.
    const float* snapValues() {
        snap_ = glm::vec3(gizmoOp_ == ui::GizmoOp::Rotate ? 15.f : 0.25f);
        return glm::value_ptr(snap_);
    }

    /// Uploads the scene objects. The buffer grows with the scene and is never empty (zero-sized
    /// bindings are invalid).
    void uploadObjects() {
        std::vector<GpuSdfObject> gpu;
        gpu.reserve(objects_.size());
        for (const SceneObject& o : objects_) gpu.push_back(pathtracer::toGpu(o));
        if (ensureCapacity(objectsBuffer_, objectCapacity_, gpu.size(), sizeof(GpuSdfObject),
                           "scene objects"))
            rebuildComputeGroup();
        if (!gpu.empty()) device_->writeBuffer(*objectsBuffer_, 0, std::as_bytes(std::span(gpu)));
    }

    /// Grows `buffer` (by doubling) to hold `count` elements; returns true if it was replaced.
    bool ensureCapacity(std::unique_ptr<rhi::Buffer>& buffer, size_t& capacity, size_t count,
                        size_t stride, const char* label) {
        const size_t needed = std::max<size_t>(count, 1);
        if (buffer && needed <= capacity) return false;
        capacity = std::max(needed, 2 * capacity);
        buffer = device_->createBuffer(
            {capacity * stride, rhi::BufferUsage::Storage | rhi::BufferUsage::CopyDst, label});
        return true;
    }

    void rebuildComputeGroup() {
        if (!image_ || !objectsBuffer_) return;
        rhi::BindGroupDesc compute;
        compute.layout = computeLayout_.get();
        compute.entries = {{kParams, paramsBuffer_.get(), 0, paramsBlock_.alignedSize()},
                           {kFrame, frameBuffer_.get(), 0, frameBlock_.alignedSize()},
                           {kImage, image_.get(), 0, 0},
                           {kObjects, objectsBuffer_.get(), 0, 0}};
        computeGroup_ = device_->createBindGroup(compute);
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
        rebuildComputeGroup();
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

    std::vector<SceneObject> objects_;
    size_t objectCapacity_ = 0;
    int selected_ = -1, addedCount_ = 0;
    bool openSelected_ = false, clickPending_ = false;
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
