// SDF path tracer: ray-marched scene (planes, boxes, spheres) with diffuse/glossy reflection,
// refraction (Schlick Fresnel), light sampling with multiple importance sampling, depth of field
// and progressive accumulation. The image resolution follows the scene window and "Save picture"
// uses asynchronous readback. The scene list (config/scene.json) holds spheres, cubes and planes
// with a material each. Objects are selected by clicking them in the scene or by dragging a
// selection box around them, several at a time, and the selection is moved, rotated and scaled
// together with a transform gizmo, or copied and pasted with Ctrl+C / Ctrl+V.
#include "CameraPanel.h"
#include "FragmentPass.h"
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
#include <cmath>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <limits>
#include <span>
#include <string>
#include <vector>

using namespace plr;

namespace {

constexpr size_t kMaxUniformObjects = 128; // MAX_OBJECTS in common.glsl
constexpr float kStartDistance = 10.f; // of the camera from the point it orbits, see rayLength()
constexpr glm::uvec2 kWorkgroup{16, 16}; // matches pathtracer.comp (256 invocations)

// One preview pixel covers at most this many image pixels in each direction, however small the
// tiles are.
constexpr float kMaxPreviewScale = 8.f;
constexpr float kPreviewCost = 2.f; // of a preview pixel, in tile pixels: high, so that moving the camera stays fluid

enum Binding : uint32_t { kParams = 0, kFrame = 1, kImage = 2, kObjects = 3, kPreview = 4 };

// The ray generation in pathtracer.comp spans ndc -1..1 vertically along the camera's up axis,
// i.e. a 90 degree vertical field of view, with world up fixed to +Y. The gizmo must use the
// same view and projection to line up with the image.
constexpr float kShaderFovYDeg = 90.f;
constexpr glm::vec3 kShaderWorldUp{0, 1, 0};

constexpr const char* kSceneFile = SHOWCASE_DIR "/config/scene.json";

// A drag shorter than this many pixels is a click (select one object), a longer one spans a
// selection box. Pasted copies are offset by kPasteOffset per paste so they do not hide inside
// the originals.
constexpr float kClickSlop = 4.f;
constexpr glm::vec3 kPasteOffset{0.25f};

using pathtracer::GpuSdfObject;
using pathtracer::SceneObject;
using pathtracer::SdfType;

class PathTracerApp final : public platform::App {
public:
    void onInit(rhi::Device& device) override {
        device_ = &device;
        ui::setSceneHint("Click an object to edit it. Right-drag to turn, scroll to zoom, F2 to fly",
                         "Tap an object to edit it. Drag to turn, pinch to zoom");
        properties_ = core::PropertySystem::fromJsonFile(SHOWCASE_DIR "/config/pathtracerProperties.json");
        quality_.init(device, SHOWCASE_DIR "/config/quality.json", {&properties_});
        frame_ = core::PropertySystem(std::vector<core::Property>{
            {"imageResolution", glm::vec2(1), glm::vec2(1), {}, {}},
            {"time", 0.f, 0.f, {}, {}},
            {"cameraPosition", glm::vec3(0), glm::vec3(0), {}, {}},
            {"cameraDirection", glm::vec3(0, 0, 1), glm::vec3(0, 0, 1), {}, {}},
            {"frameCounter", 0, 0, {}, {}},
            {"objectCount", 0, 0, {}, {}},
            {"autoFocalDepth", 0.f, 0.f, {}, {}},
            {"previewResolution", glm::vec2(1), glm::vec2(1), {}, {}},
            {"previewSeed", 0, 0, {}, {}},
            {"tracePreview", false, false, {}, {}},
        });

        const std::vector<std::filesystem::path> includes{SHOWCASE_DIR "/shaders"};
        const std::string shaders = SHOWCASE_DIR "/shaders/";

        // WebGPU does not allow read-write storage in the fragment stage: the display pass sees
        // the accumulation image through a read-only layout.
        using S = rhi::ShaderStage;
        using T = rhi::BindingType;
        // Without compute shaders and storage buffers (WebGL 2) a fragment shader does the same
        // work: the image is two textures, the last one read while the next one is written.
        useCompute_ = device.features().compute;
        if (useCompute_) {
            traceLayout_ = device.createBindGroupLayout(
                {{{kParams, T::UniformBuffer, S::Compute, false},
                  {kFrame, T::UniformBuffer, S::Compute, false},
                  {kImage, T::StorageBuffer, S::Compute, false},
                  {kObjects, T::ReadOnlyStorageBuffer, S::Compute, false}}});
            renderLayout_ = device.createBindGroupLayout(
                {{{kFrame, T::UniformBuffer, S::Fragment, false},
                  {kImage, T::ReadOnlyStorageBuffer, S::Fragment, false},
                  {kPreview, T::ReadOnlyStorageBuffer, S::Fragment, false}}});
            calculate_ = std::make_unique<shader::ReloadableComputePipeline>(
                device, shaders + "pathtracer.comp", includes,
                std::vector<rhi::BindGroupLayout*>{traceLayout_.get()});
        } else {
            traceLayout_ = device.createBindGroupLayout(
                {{{kParams, T::UniformBuffer, S::Fragment, false},
                  {kFrame, T::UniformBuffer, S::Fragment, false},
                  showcase::fetchedTexture(kImage),
                  {kObjects, T::UniformBuffer, S::Fragment, false}}});
            renderLayout_ = device.createBindGroupLayout(
                {{{kFrame, T::UniformBuffer, S::Fragment, false},
                  showcase::fetchedTexture(kImage),
                  showcase::fetchedTexture(kPreview)}});
            trace_ = showcase::fragmentPipeline(device, shaders, "webgl/pathtracer.frag", *traceLayout_,
                                                rhi::Format::RGBA32Float, "screenquad.vert");
            objectCapacity_ = kMaxUniformObjects;
            objectsBuffer_ = uniform(objectCapacity_ * sizeof(GpuSdfObject), "scene objects");
        }
        rhi::RenderPipelineDesc rp;
        rp.bindGroupLayouts = {renderLayout_.get()};
        rp.colorFormats = {rhi::Format::RGBA8Unorm};
        render_ = std::make_unique<shader::ReloadableRenderPipeline>(
            device, shaders + "screenquad.vert",
            shaders + (useCompute_ ? "screenquad.frag" : "webgl/screenquad.frag"), includes, rp);

        for (const auto& b : useCompute_ ? calculate_->blocks() : trace_->fragmentBlocks()) {
            if (b.set == 0 && b.binding == kParams) paramsBlock_ = b;
            if (b.set == 0 && b.binding == kFrame) frameBlock_ = b;
        }
        if (!paramsBlock_.size || !frameBlock_.size) throw std::runtime_error("uniform blocks not found");
        paramsBuffer_ = uniform(paramsBlock_.size, "params");
        frameBuffer_ = uniform(frameBlock_.size, "frame");
        loadSceneFile();

        // The orbit keeps its own center and writes it to the camera on the first update: without
        // this it would pull the camera's center back to the origin and lose the configured one.
        orbit_.setCenter(camera_.center());
        resizeImage({1024, 576});
    }

    void onGui() override {
        // The image so far was made with other settings: start again.
        if (showcase::performancePanel(dt_, quality_)) update_ = true;
        scenePanel();
        ui::propertyPanel("Path tracer", properties_, {10, 170}, {310, 250});
        if (cameraPanel_.show(camera_)) cameraPanel_.syncControls(camera_, orbit_, free_);

        const glm::uvec2 size = ui::beginSceneViewport("Scene", *color_);
        if (size.x > 0 && size.y > 0) {
            pendingSize_ = quality_.renderSize(size);
            const glm::mat4 view = glm::lookAt(camera_.eye(), camera_.center(), kShaderWorldUp);
            const glm::mat4 projection = glm::perspective(
                glm::radians(kShaderFovYDeg), float(size_.x) / float(size_.y), 0.01f, 1000.f);
            selectionInput(view, projection); // before gizmo(): the image is still the last item
            transformGizmo(view, projection);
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

        const bool reloaded = (useCompute_ ? calculate_->update() : trace_->update()) | render_->update();
        if (reloaded || update_) 
            reset();

        if (pendingSize_ != size_) 
            resizeImage(pendingSize_);
    }

    void onRender() override {
        std::vector<std::byte> params(paramsBlock_.size);
        core::PropertySystem sent = properties_;
        sent.set<float>("maximalRayMarchingDistance", rayLength());
        for (const auto& p : sent.writeToBlock(paramsBlock_, params)) warnOnce(p);
        device_->writeBuffer(*paramsBuffer_, 0, params);

        frame_.set<glm::vec2>("imageResolution", glm::vec2(size_));
        frame_.set<float>("time", time_());
        frame_.set<glm::vec3>("cameraPosition", camera_.eye());
        frame_.set<glm::vec3>("cameraDirection", glm::normalize(camera_.center() - camera_.eye()));
        frame_.set<int>("frameCounter", iteration_);
        frame_.set<int>("objectCount", int(uploadObjects())); // may replace the buffer and the bind group
        frame_.set<float>("autoFocalDepth", autoFocalDepth());
        // The first frame after a reset shows the whole image coarsely, and the tiles then replace
        // it one by one. While the camera moves every frame is such a first frame.
        const bool preview = update_;
        frame_.set<glm::vec2>("previewResolution", glm::vec2(previewSize_));
        frame_.set<int>("previewSeed", previewCount_);
        frame_.set<bool>("tracePreview", preview);
        std::vector<std::byte> frame(frameBlock_.size);
        for (const auto& p : frame_.writeToBlock(frameBlock_, frame)) warnOnce(p);
        device_->writeBuffer(*frameBuffer_, 0, frame);

        auto encoder = device_->createCommandEncoder();
        if (!useCompute_ && preview) {
            showcase::fragmentPass(*encoder, *trace_, *traceGroups_[current_], *previewTexture_);
        } else if (!useCompute_) {
            showcase::fragmentPass(*encoder, *trace_, *traceGroups_[current_], *imageTextures_[current_ ^ 1]);
            current_ ^= 1;
        } else {
            auto pass = encoder->beginComputePass();
            pass->setPipeline(calculate_->pipeline());
            pass->setBindGroup(0, preview ? *previewTraceGroup_ : *traceGroups_[0]);
            // One tile of the image per dispatch; pathtracer.comp picks which one from the frame
            // counter and steps through them, so every pixel is sampled once per cycle. A tile
            // wider or taller than the image would only add invocations that find themselves
            // outside it and return, so clamp: the tile that covers the image is the only tile,
            // which is what the shader's tile count says too, and the largest tile sizes become
            // a full frame per dispatch at no extra cost.
            const glm::uvec2 groups =
                ((preview ? previewSize_ : tileSize()) + kWorkgroup - glm::uvec2(1)) / kWorkgroup;
            pass->dispatch(groups.x, groups.y);
            pass->end();
        }
        {
            rhi::RenderPassDesc desc;
            desc.colorAttachments = {{color_.get(), rhi::LoadOp::Clear, {0.f, 0.f, 0.f, 1.f}}};
            auto pass = encoder->beginRenderPass(desc);
            pass->setPipeline(render_->pipeline());
            pass->setBindGroup(0, *renderGroups_[current_]);
            pass->draw(3);
            pass->end();
        }
        device_->submit(*encoder);

        if (preview) ++previewCount_;
        else ++iteration_;
        update_ = false;
    }

private:
    /// The part of the image one frame samples: a tile, or all of it if the tile is larger.
    glm::uvec2 tileSize() const {
        return glm::min(glm::uvec2(1u << uint32_t(properties_.get<int>("tileSizeExponent"))), size_);
    }

    /// The "Ray length" setting, plus the way the camera has moved back beyond its start: zooming
    /// out has no limit, and with a fixed length the scene would vanish at that distance.
    float rayLength() const {
        const float back = glm::distance(camera_.eye(), orbit_.center()) - kStartDistance;
        return properties_.get<float>("maximalRayMarchingDistance") + std::max(0.f, back);
    }

    /// Distance from the camera to what its centre ray hits, for the automatic focal depth, or 0
    /// if the ray leaves the scene (the shader then falls back to the focalDepth slider). The
    /// shader used to march this ray itself, which recomputed one and the same scalar in every
    /// invocation; once per frame on the CPU copy of the distance fields it costs nothing.
    float autoFocalDepth() {
        if (!properties_.get<bool>("withFocalDepth") || !properties_.get<bool>("automatic"))
            return 0.f;
        const auto hit = pathtracer::march(
            objects_, camera_.eye(), glm::normalize(camera_.center() - camera_.eye()),
            properties_.get<int>("maximalRayMarchingSteps"),
            rayLength(), 1e-4f,
            1.f / float(std::max(1u, size_.y))); // matches hitEpsilon() in pathtracer.comp
        return hit.objIdx >= 0 ? hit.t : 0.f;
    }

    /// Scene list: gizmo settings, add / remove objects, and per object its shape, transform and
    /// material. Objects are selected by clicking them in the scene, not here; the selected one is
    /// highlighted and opened.
    void scenePanel() {
        if (ui::beginPanel("Objects", {10, 430}, {310, 210})) {
            gizmoSettings();
            ImGui::SeparatorText("Add");
            addButton("Sphere", SdfType::Sphere);
            ImGui::SameLine();
            addButton("Cube", SdfType::Cube);
            ImGui::SameLine();
            addButton("Plane", SdfType::Plane);

            ImGui::SeparatorText("Selection");
            selectionBar();

            ImGui::SeparatorText("All objects");
            int remove = -1;
            for (int i = 0; i < int(objects_.size()); ++i) {
                ImGui::PushID(i);
                if (objectEditor(objects_[size_t(i)], isSelected(i))) remove = i;
                ImGui::PopID();
            }
            openSelected_ = false;
            if (remove >= 0) removeObjects({remove});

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
        ui::endPanel();
    }

    void gizmoSettings() {
        ui::Flow row;
        auto opButton = [&](const char* label, ui::GizmoOp op) {
            if (row.radioButton(label, gizmoOp_ == op)) gizmoOp_ = op;
        };
        opButton("Move", ui::GizmoOp::Translate);
        opButton("Rotate", ui::GizmoOp::Rotate);
        opButton("Scale", ui::GizmoOp::Scale);
        opButton("All", ui::GizmoOp::Universal);
        bool local = gizmoSpace_ == ui::GizmoSpace::Local;
        if (ImGui::Checkbox("Local space", &local))
            gizmoSpace_ = local ? ui::GizmoSpace::Local : ui::GizmoSpace::World;
        ImGui::SameLine();
        ImGui::Checkbox("Snap", &snapEnabled_);
        if (ui::compact()) {
            ImGui::TextDisabled("Tap an object to select it");
            return;
        }
        ImGui::PushStyleColor(ImGuiCol_Text, ImGui::GetStyleColorVec4(ImGuiCol_TextDisabled));
        ImGui::TextWrapped("Click: select, drag: box select, Shift/Ctrl: add");
        ImGui::TextWrapped("Ctrl+C/Ctrl+V: copy/paste, Del: remove, Esc: deselect");
        ImGui::PopStyleColor();
    }

    /// How much is selected, and the clipboard buttons (the same as Ctrl+C / Ctrl+V over the
    /// scene, for when the scene does not have the keyboard).
    void selectionBar() {
        if (selection_.empty()) ImGui::TextDisabled("nothing selected");
        else if (selection_.size() == 1) ImGui::Text("%s", objects_[size_t(selection_[0])].name.c_str());
        else ImGui::Text("%d objects", int(selection_.size()));

        ImGui::BeginDisabled(selection_.empty());
        if (ImGui::Button("Copy")) copySelection();
        ImGui::EndDisabled();
        ImGui::SameLine();
        ImGui::BeginDisabled(clipboard_.empty());
        if (ImGui::Button("Paste")) pasteClipboard();
        ImGui::EndDisabled();
        ImGui::SameLine();
        ImGui::BeginDisabled(selection_.empty());
        if (ImGui::Button("Remove")) removeObjects(selection_);
        ImGui::EndDisabled();
        if (!clipboard_.empty()) {
            ImGui::SameLine();
            ImGui::TextDisabled("(%d copied)", int(clipboard_.size()));
        }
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

    /// Mouse and keyboard over the scene image. A left click (no drag, not on the gizmo) selects
    /// the object under the cursor, a left drag spans a selection box and takes everything it
    /// touches; Shift or Ctrl adds to the selection instead of replacing it. Clicking empty space
    /// deselects. Del removes the selection, Esc clears it, Ctrl+C / Ctrl+V copy and paste it.
    void selectionInput(const glm::mat4& view, const glm::mat4& projection) {
        const bool hovered = ImGui::IsItemHovered();
        imageMin_ = ImGui::GetItemRectMin();
        imageSize_ = ImGui::GetItemRectSize();
        const ImGuiIO& io = ImGui::GetIO();

        if (hovered && ImGui::IsMouseClicked(ImGuiMouseButton_Left) && !ui::gizmoCapturingMouse()) {
            dragging_ = true;
            dragStart_ = ImGui::GetMousePos();
        }
        if (dragging_ && ui::gizmoCapturingMouse()) dragging_ = false; // a gizmo handle took it
        if (dragging_) {
            const ImVec2 mouse = ImGui::GetMousePos();
            const float dx = mouse.x - dragStart_.x, dy = mouse.y - dragStart_.y;
            const bool isBox = dx * dx + dy * dy >= kClickSlop * kClickSlop;
            if (isBox && ImGui::IsMouseDown(ImGuiMouseButton_Left)) drawSelectionBox(mouse);
            if (ImGui::IsMouseReleased(ImGuiMouseButton_Left)) {
                dragging_ = false;
                const bool add = io.KeyShift || io.KeyCtrl;
                if (isBox) boxSelect(projection * view, mouse, add);
                else if (hovered) clickSelect(view, projection, mouse, add);
            }
        }

        if (hovered && !io.WantTextInput) {
            if (ImGui::IsKeyPressed(ImGuiKey_Escape)) setSelection({});
            if (ImGui::IsKeyPressed(ImGuiKey_Delete)) removeObjects(selection_);
            if (io.KeyCtrl && ImGui::IsKeyPressed(ImGuiKey_C)) copySelection();
            if (io.KeyCtrl && ImGui::IsKeyPressed(ImGuiKey_V)) pasteClipboard();
        }
    }

    void drawSelectionBox(ImVec2 mouse) const {
        ImDrawList* draw = ImGui::GetWindowDrawList();
        const ImVec2 lo(std::min(dragStart_.x, mouse.x), std::min(dragStart_.y, mouse.y));
        const ImVec2 hi(std::max(dragStart_.x, mouse.x), std::max(dragStart_.y, mouse.y));
        draw->AddRectFilled(lo, hi, IM_COL32(120, 170, 255, 40));
        draw->AddRect(lo, hi, IM_COL32(150, 190, 255, 220));
    }

    /// Ray through the cursor: the first object it hits, or nothing.
    void clickSelect(const glm::mat4& view, const glm::mat4& projection, ImVec2 mouse, bool add) {
        const glm::vec2 ndc(2.f * (mouse.x - imageMin_.x) / imageSize_.x - 1.f,
                            1.f - 2.f * (mouse.y - imageMin_.y) / imageSize_.y);
        const glm::mat4 inv = glm::inverse(projection * view);
        const glm::vec4 near = inv * glm::vec4(ndc, -1.f, 1.f), far = inv * glm::vec4(ndc, 1.f, 1.f);
        const glm::vec3 dir = glm::normalize(glm::vec3(far) / far.w - glm::vec3(near) / near.w);
        const int hit = pathtracer::pick(objects_, camera_.eye(), dir,
                                         properties_.get<int>("maximalRayMarchingSteps"),
                                         rayLength());
        if (add && hit >= 0) toggleSelected(hit);
        else select(hit);
    }

    /// Every object whose projected bounds touch the dragged rectangle. Objects behind the
    /// camera are skipped; a plane is infinite, so only its origin is tested.
    void boxSelect(const glm::mat4& viewProjection, ImVec2 mouse, bool add) {
        const ImVec2 lo(std::min(dragStart_.x, mouse.x), std::min(dragStart_.y, mouse.y));
        const ImVec2 hi(std::max(dragStart_.x, mouse.x), std::max(dragStart_.y, mouse.y));
        std::vector<int> hits;
        for (int i = 0; i < int(objects_.size()); ++i) {
            ImVec2 boundsMin, boundsMax;
            if (!projectBounds(objects_[size_t(i)], viewProjection, boundsMin, boundsMax)) continue;
            if (boundsMax.x < lo.x || boundsMin.x > hi.x) continue;
            if (boundsMax.y < lo.y || boundsMin.y > hi.y) continue;
            hits.push_back(i);
        }
        if (!add) {
            setSelection(std::move(hits));
            return;
        }
        for (int i : hits)
            if (!isSelected(i)) selection_.push_back(i);
        std::sort(selection_.begin(), selection_.end());
        openSelected_ = selection_.size() == 1;
    }

    /// Screen rectangle covering the object's transformed local bounds. False if it is entirely
    /// behind the camera.
    bool projectBounds(const SceneObject& o, const glm::mat4& viewProjection, ImVec2& outMin,
                       ImVec2& outMax) const {
        const glm::vec3 e = pathtracer::localExtents(o);
        const glm::mat4 toClip = viewProjection * o.model();
        glm::vec2 lo(std::numeric_limits<float>::max()), hi(std::numeric_limits<float>::lowest());
        bool visible = false;
        for (int c = 0; c < 8; ++c) {
            const glm::vec4 corner((c & 1) ? e.x : -e.x, (c & 2) ? e.y : -e.y, (c & 4) ? e.z : -e.z, 1.f);
            const glm::vec4 clip = toClip * corner;
            if (clip.w <= 1e-4f) continue; // behind the camera: no meaningful screen position
            const glm::vec2 ndc(clip.x / clip.w, clip.y / clip.w);
            lo = glm::min(lo, ndc);
            hi = glm::max(hi, ndc);
            visible = true;
        }
        if (!visible) return false;
        outMin = {imageMin_.x + (lo.x * 0.5f + 0.5f) * imageSize_.x,
                  imageMin_.y + (0.5f - hi.y * 0.5f) * imageSize_.y};
        outMax = {imageMin_.x + (hi.x * 0.5f + 0.5f) * imageSize_.x,
                  imageMin_.y + (0.5f - lo.y * 0.5f) * imageSize_.y};
        return true;
    }

    /// One gizmo for the whole selection: it sits on the object itself when one is selected and
    /// at the centre of the selection otherwise, and every object follows the frame's change.
    void transformGizmo(const glm::mat4& view, const glm::mat4& projection) {
        if (selection_.empty()) return;
        // While a handle is held the frame is the gizmo's to move; otherwise it follows the
        // objects (they can be edited in the scene list, added, removed).
        if (!ui::gizmoCapturingMouse()) pivot_ = selectionPivot();
        glm::mat4 frame = pivot_;
        if (!ui::gizmo(view, projection, frame, gizmoOp_, gizmoSpace_,
                       snapEnabled_ ? snapValues() : nullptr, 0))
            return;
        const glm::mat4 delta = frame * glm::inverse(pivot_);
        for (int i : selection_) {
            // A collapsed axis has no inverse: setModel keeps the last usable transform.
            if (objects_[size_t(i)].setModel(delta * objects_[size_t(i)].model())) update_ = true;
        }
        pivot_ = frame;
    }

    /// The frame the gizmo starts from: the object's own transform for a single selection (so
    /// local space means its axes), a plain frame at the centre of gravity for several.
    glm::mat4 selectionPivot() const {
        if (selection_.size() == 1) return objects_[size_t(selection_[0])].model();
        glm::vec3 centre(0.f);
        for (int i : selection_) centre += objects_[size_t(i)].position;
        return glm::translate(glm::mat4(1.f), centre / float(selection_.size()));
    }

    bool isSelected(int index) const {
        return std::find(selection_.begin(), selection_.end(), index) != selection_.end();
    }

    /// Selects one object, or nothing for a negative index.
    void select(int index) {
        selection_.clear();
        if (index >= 0) selection_.push_back(index);
        openSelected_ = index >= 0;
    }

    void setSelection(std::vector<int> indices) {
        std::sort(indices.begin(), indices.end());
        selection_ = std::move(indices);
        openSelected_ = selection_.size() == 1;
    }

    void toggleSelected(int index) {
        const auto it = std::find(selection_.begin(), selection_.end(), index);
        if (it != selection_.end()) selection_.erase(it);
        else selection_.insert(std::upper_bound(selection_.begin(), selection_.end(), index), index);
        openSelected_ = selection_.size() == 1;
    }

    /// Copies of the selected objects, kept until the next copy.
    void copySelection() {
        clipboard_.clear();
        for (int i : selection_) clipboard_.push_back(objects_[size_t(i)]);
        pasteCount_ = 0;
    }

    /// Appends the clipboard, offset by kPasteOffset per paste so repeated pastes step away from
    /// the originals instead of stacking, and selects what was pasted.
    void pasteClipboard() {
        if (clipboard_.empty()) return;
        ++pasteCount_;
        std::vector<int> pasted;
        for (SceneObject o : clipboard_) {
            o.position += kPasteOffset * float(pasteCount_);
            o.name += " copy";
            pasted.push_back(int(objects_.size()));
            objects_.push_back(std::move(o));
        }
        setSelection(std::move(pasted));
        update_ = true;
    }

    /// Removes the given objects and drops them from the selection.
    void removeObjects(std::vector<int> indices) {
        if (indices.empty()) return;
        std::sort(indices.begin(), indices.end(), std::greater<int>());
        for (int i : indices) objects_.erase(objects_.begin() + i);
        std::vector<int> kept;
        for (int i : selection_) {
            if (std::find(indices.begin(), indices.end(), i) != indices.end()) continue;
            kept.push_back(i - int(std::count_if(indices.begin(), indices.end(),
                                                 [i](int r) { return r < i; })));
        }
        setSelection(std::move(kept));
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
    /// bindings are invalid). As a uniform buffer it has a fixed size, and what does not fit is not
    /// drawn. Returns the number of objects in it.
    size_t uploadObjects() {
        std::vector<GpuSdfObject> gpu;
        gpu.reserve(objects_.size());
        for (const SceneObject& o : objects_) gpu.push_back(pathtracer::toGpu(o));
        if (!useCompute_ && gpu.size() > objectCapacity_) {
            warnOnce("WebGL 2 draws only the first " + std::to_string(objectCapacity_) + " objects");
            gpu.resize(objectCapacity_);
        }
        if (ensureCapacity(objectsBuffer_, objectCapacity_, gpu.size(), sizeof(GpuSdfObject),
                           "scene objects"))
            rebuildTraceGroups();
        if (!gpu.empty()) device_->writeBuffer(*objectsBuffer_, 0, std::as_bytes(std::span(gpu)));
        return gpu.size();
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

    /// The accumulation image as a binding: the buffer, or the texture that holds it when `current_` is i.
    rhi::BindGroupEntry imageEntry(int i) {
        if (useCompute_) return {kImage, image_.get(), 0, 0};
        return {kImage, nullptr, 0, 0, imageTextures_[i].get()};
    }

    void rebuildTraceGroups() {
        if ((useCompute_ && !image_) || (!useCompute_ && !imageTextures_[0]) || !objectsBuffer_) return;
        auto group = [&](rhi::BindGroupEntry image) {
            rhi::BindGroupDesc trace;
            trace.layout = traceLayout_.get();
            trace.entries = {{kParams, paramsBuffer_.get(), 0, paramsBlock_.alignedSize()},
                             {kFrame, frameBuffer_.get(), 0, frameBlock_.alignedSize()},
                             image,
                             {kObjects, objectsBuffer_.get(), 0, 0}};
            return device_->createBindGroup(trace);
        };
        for (int i = 0; i < (useCompute_ ? 1 : 2); ++i) traceGroups_[i] = group(imageEntry(i));
        // The compute pass writes the preview through the binding that otherwise holds the image.
        if (previewBuffer_) previewTraceGroup_ = group({kImage, previewBuffer_.get(), 0, 0});
    }

    void rebuildRenderGroups() {
        for (int i = 0; i < (useCompute_ ? 1 : 2); ++i) {
            rhi::BindGroupDesc render;
            render.layout = renderLayout_.get();
            render.entries = {{kFrame, frameBuffer_.get(), 0, frameBlock_.alignedSize()}, imageEntry(i)};
            if (useCompute_) render.entries.push_back({kPreview, previewBuffer_.get(), 0, 0});
            else render.entries.push_back({kPreview, nullptr, 0, 0, previewTexture_.get()});
            renderGroups_[i] = device_->createBindGroup(render);
        }
    }

    /// Sizes the preview so that tracing it takes about as long as one tile: showing the whole
    /// image while the camera moves then costs about as much as any other frame.
    void resizePreview() {
        const glm::vec2 tile(tileSize()), image(size_);
        const float scale = std::min(
            std::sqrt(kPreviewCost * image.x * image.y / (tile.x * tile.y)), kMaxPreviewScale);
        const glm::uvec2 size(glm::ceil(image / scale));
        if (size == previewSize_) return;
        previewSize_ = size;
        if (useCompute_) {
            previewBuffer_ = device_->createBuffer(
                {uint64_t(size.x) * size.y * 4 * sizeof(float), rhi::BufferUsage::Storage, "preview image"});
        } else {
            rhi::TextureDesc td;
            td.width = size.x;
            td.height = size.y;
            td.format = rhi::Format::RGBA32Float;
            td.usage = rhi::TextureUsage::RenderTarget | rhi::TextureUsage::Sampled;
            td.label = "preview image";
            previewTexture_ = device_->createTexture(td);
        }
        rebuildTraceGroups();
        rebuildRenderGroups();
    }

    float time_() const {
        return std::chrono::duration<float>(std::chrono::steady_clock::now() - start_).count();
    }

    std::unique_ptr<rhi::Buffer> uniform(uint64_t size, const char* label) {
        return device_->createBuffer({rhi::alignUp(size, 16),
                                      rhi::BufferUsage::Uniform | rhi::BufferUsage::CopyDst, label});
    }

    /// Clears the accumulation image; the next frame draws the preview.
    void reset() {
        iteration_ = 0;
        update_ = true;
        resizePreview();
        if (!useCompute_) {
            rhi::RenderPassDesc clear;
            clear.colorAttachments = {{imageTextures_[current_].get(), rhi::LoadOp::Clear, {0, 0, 0, 0}}};
            auto encoder = device_->createCommandEncoder();
            encoder->beginRenderPass(clear)->end();
            device_->submit(*encoder);
            return;
        }
        std::vector<float> zeros(uint64_t(size_.x) * size_.y * 4, 0.f);
        device_->writeBuffer(*image_, 0, std::as_bytes(std::span(zeros)));
    }

    void resizeImage(glm::uvec2 size) {
        size_ = pendingSize_ = size;
        if (useCompute_) {
            image_ = device_->createBuffer({uint64_t(size.x) * size.y * 4 * sizeof(float),
                                            rhi::BufferUsage::Storage | rhi::BufferUsage::CopyDst |
                                                rhi::BufferUsage::CopySrc,
                                            "accumulation image"});
        } else {
            for (auto& texture : imageTextures_) {
                rhi::TextureDesc td;
                td.width = size.x;
                td.height = size.y;
                td.format = rhi::Format::RGBA32Float;
                td.usage = rhi::TextureUsage::RenderTarget | rhi::TextureUsage::Sampled |
                           rhi::TextureUsage::CopySrc;
                td.label = "accumulation image";
                texture = device_->createTexture(td);
            }
        }
        previewSize_ = {}; // reset() makes a new preview, and the bind groups for both images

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

    /// Asynchronous readback of the accumulation image, written as PNG when it arrives.
    void savePicture() {
        const glm::uvec2 size = size_;
        char name[64];
        const std::time_t now = std::time(nullptr);
        std::strftime(name, sizeof name, "pathtracer_%Y-%m-%d_%H-%M-%S.png", std::localtime(&now));
        const std::string file = name;
        std::printf("[pathtracer] saving %s ...\n", name);
        auto write = [size, file](std::span<const std::byte> bytes) {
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
        };
        if (useCompute_)
            device_->readBufferAsync(*image_, 0, uint64_t(size.x) * size.y * 4 * sizeof(float), write);
        else
            device_->readTextureAsync(*imageTextures_[current_], write);
    }

    void warnOnce(const std::string& message) {
        if (message == lastWarning_) return;
        lastWarning_ = message;
        std::fprintf(stderr, "[pathtracer] %s\n", message.c_str());
    }

    rhi::Device* device_ = nullptr;
    core::PropertySystem properties_, frame_;
    showcase::QualityControl quality_;
    shader::BlockInfo paramsBlock_, frameBlock_;

    core::PerspectiveCamera camera_{{-9.959, 2.903, 0.056}, {0.0, 2.0, 0.0}, {0.090, 0.996, -0.001}};
    core::OrbitalControls orbit_{0.005f, 0.2f, {0, 0, 0}, {0, 1, 0}};
    core::FreeControls free_{0.005f, 0.8f, {0, 1, 0}};
    bool useOrbit_ = true;
    showcase::CameraPanel cameraPanel_;

    std::vector<SceneObject> objects_;
    size_t objectCapacity_ = 0;
    int addedCount_ = 0;
    std::vector<int> selection_;        // indices into objects_, ascending
    std::vector<SceneObject> clipboard_;
    int pasteCount_ = 0;                // pastes since the last copy, for the offset
    glm::mat4 pivot_{1.f};              // frame the gizmo moves, shared by the selection
    bool openSelected_ = false;
    bool dragging_ = false;             // left button went down on the scene image
    ImVec2 dragStart_{}, imageMin_{}, imageSize_{};
    ui::GizmoOp gizmoOp_ = ui::GizmoOp::Translate;
    ui::GizmoSpace gizmoSpace_ = ui::GizmoSpace::World;
    bool snapEnabled_ = false;
    glm::vec3 snap_{0.25f};

    bool useCompute_ = true;
    std::unique_ptr<rhi::BindGroupLayout> traceLayout_, renderLayout_;
    std::unique_ptr<shader::ReloadableComputePipeline> calculate_;
    std::unique_ptr<shader::ReloadableRenderPipeline> trace_, render_; // trace_ replaces calculate_ without compute
    std::unique_ptr<rhi::Buffer> paramsBuffer_, frameBuffer_, image_, objectsBuffer_;
    std::unique_ptr<rhi::Texture> imageTextures_[2]; // replace image_ without compute
    int current_ = 0; // which of the two holds the image
    std::unique_ptr<rhi::BindGroup> traceGroups_[2], renderGroups_[2];
    std::unique_ptr<rhi::Buffer> previewBuffer_;
    std::unique_ptr<rhi::Texture> previewTexture_; // replaces previewBuffer_ without compute
    std::unique_ptr<rhi::BindGroup> previewTraceGroup_; // compute only
    glm::uvec2 previewSize_{};
    int previewCount_ = 0;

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
