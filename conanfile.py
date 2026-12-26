from conan import ConanFile
from conan.tools.cmake import CMakeToolchain, cmake_layout


class Showcases(ConanFile):
    name = "showcases"
    settings = "os", "compiler", "build_type", "arch"
    generators = "CMakeDeps"

    def requirements(self):
        # The engine is built from source with this project (see CMakeLists.txt), so its
        # dependencies are listed here, at the versions in plr-engine's conanfile.py. Exact
        # revisions are pinned in conan.lock. Replace with requires("plr-engine/<version>") once
        # the engine package exports a CMake config.
        self.requires("glm/1.0.1")
        self.requires("nlohmann_json/3.11.3")
        self.requires("imgui/1.92.7-docking")
        self.requires("stb/cci.20240531")
        self.requires("zlib/1.3.1") # splat: SPZ files are compressed with gzip
        if self.settings.os != "Emscripten":
            # Desktop only: window/context, GL loader and the runtime shader compiler. The web build
            # uses emscripten's GLFW port and WGSL produced at build time.
            self.requires("glfw/3.4")
            self.requires("glew/2.2.0")
            self.requires("glslang/1.4.350.0")
            self.requires("spirv-cross/1.4.350.0")

    def build_requirements(self):
        if self.settings.os != "Emscripten":
            # The engine's CMake needs glslangValidator at configure time (cmake/PlrShaders.cmake).
            self.tool_requires("glslang/<host_version>")

    def layout(self):
        cmake_layout(self)

    def generate(self):
        CMakeToolchain(self).generate()
