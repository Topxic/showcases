#pragma once

#include "GLDevice.h"

#include <GL/glew.h>
#include <GLFW/glfw3.h>

#include <memory>
#include <stdexcept>

namespace splat {

/// An OpenGL device without anything on the screen, for command line tools and tests.
class HiddenWindow {
public:
    HiddenWindow() {
        if (!glfwInit()) throw std::runtime_error("There is no display");
        glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
        glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
        glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
        glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
        window_ = glfwCreateWindow(64, 64, "splat", nullptr, nullptr);
        if (!window_) throw std::runtime_error("OpenGL 4.3 is not available");
        glfwMakeContextCurrent(window_);
        glewExperimental = GL_TRUE;
        glewInit();
        glGetError(); // glewInit leaves an error behind on core profiles
        device_ = plr::rhi::gl::createDevice();
    }
    ~HiddenWindow() {
        device_.reset();
        glfwDestroyWindow(window_);
        glfwTerminate();
    }
    HiddenWindow(const HiddenWindow&) = delete;

    plr::rhi::Device& device() { return *device_; }

private:
    GLFWwindow* window_ = nullptr;
    std::unique_ptr<plr::rhi::Device> device_;
};

} // namespace splat
