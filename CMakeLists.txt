cmake_minimum_required(VERSION 3.24)
project(showcases VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# The engine is consumed from a sibling checkout until it is published as a Conan package
# (plan §4: `conan editable add ../darling-engine` for local development).
set(DARLING_ENGINE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../darling-engine" CACHE PATH "darling-engine checkout")
set(DARLING_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(DARLING_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
add_subdirectory(${DARLING_ENGINE_DIR} darling-engine)

add_library(showcase_common INTERFACE)
target_include_directories(showcase_common INTERFACE common)
target_link_libraries(showcase_common INTERFACE darling::darling)
if(MSVC)
    target_compile_options(showcase_common INTERFACE /W4)
else()
    target_compile_options(showcase_common INTERFACE -Wall -Wextra)
endif()

# Desktop: shaders and presets are read from the source tree at runtime (hot reload).
# Web: shaders are compiled to WGSL at build time, and shaders + presets are preloaded into the
# wasm file system under /app, so the same `SHOWCASE_DIR "/shaders/x.comp"` paths work.
function(add_showcase name)
    file(GLOB extra CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/${name}/*_impl.cpp)
    add_executable(${name} ${name}/main.cpp ${extra})
    target_link_libraries(${name} PRIVATE showcase_common)
    if(EMSCRIPTEN)
        set(app_dir ${CMAKE_CURRENT_SOURCE_DIR}/${name})
        file(GLOB shader_files RELATIVE ${app_dir}/shaders CONFIGURE_DEPENDS
             ${app_dir}/shaders/*.vert ${app_dir}/shaders/*.frag ${app_dir}/shaders/*.comp)
        darling_add_web_shaders(${name} MOUNT /app/shaders
            OUT ${CMAKE_CURRENT_BINARY_DIR}/${name}-web/shaders
            SRC ${app_dir}/shaders INCLUDES ${app_dir}/shaders FILES ${shader_files})
        file(GLOB config_files CONFIGURE_DEPENDS ${app_dir}/config/*)
        set_property(TARGET ${name} APPEND PROPERTY LINK_DEPENDS ${config_files} ${DARLING_ENGINE_DIR}/web/shell.html)
        target_link_options(${name} PRIVATE
            "SHELL:--preload-file ${app_dir}/config@/app/config"
            "SHELL:--shell-file ${DARLING_ENGINE_DIR}/web/shell.html")
        target_compile_definitions(${name} PRIVATE SHOWCASE_DIR="/app")
        set_target_properties(${name} PROPERTIES SUFFIX ".html")
    else()
        target_compile_definitions(${name} PRIVATE SHOWCASE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/${name}")
    endif()
endfunction()

foreach(app smoke3d smoke2d cloud pathtracer)
    if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${app}/main.cpp)
        add_showcase(${app})
    endif()
endforeach()

if(TARGET pathtracer)
    find_package(stb REQUIRED)
    target_link_libraries(pathtracer PRIVATE stb::stb)
endif()
