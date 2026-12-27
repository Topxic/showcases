cmake_minimum_required(VERSION 3.24)
project(showcases VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# The engine. By default the commit below is fetched, so a fresh clone builds the same engine
# every time. For working on both repositories at once, point PLR_ENGINE_DIR at a checkout
# (-DPLR_ENGINE_DIR=../plr-engine) or set PLR_USE_SIBLING_ENGINE=ON to use ../plr-engine;
# add_subdirectory then keeps both trees in one build, so edits to either are picked up.
# Bump PLR_ENGINE_COMMIT (and conan.lock, if the engine's dependencies changed) to update.
set(PLR_ENGINE_COMMIT 58cc7e784078c4f5a2c9a6787e3b041032d7374b CACHE STRING "plr-engine commit to fetch when PLR_ENGINE_DIR is empty")
option(PLR_USE_SIBLING_ENGINE "Build against ../plr-engine instead of PLR_ENGINE_COMMIT" OFF)
set(PLR_ENGINE_DIR "" CACHE PATH "plr-engine checkout to build against (overrides PLR_ENGINE_COMMIT)")
if(NOT PLR_ENGINE_DIR AND PLR_USE_SIBLING_ENGINE)
    set(PLR_ENGINE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../plr-engine")
endif()

set(PLR_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(PLR_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
option(SHOWCASES_BUILD_TESTS "Build the shader checks and render regression tests" ON)
if(SHOWCASES_BUILD_TESTS AND NOT EMSCRIPTEN)
    set(PLR_BUILD_TESTING_SUPPORT ON CACHE BOOL "" FORCE) # plr-golden, plr_add_render_test
endif()

if(PLR_ENGINE_DIR)
    message(STATUS "plr-engine: ${PLR_ENGINE_DIR}")
    add_subdirectory(${PLR_ENGINE_DIR} plr-engine)
else()
    message(STATUS "plr-engine: commit ${PLR_ENGINE_COMMIT}")
    include(FetchContent)
    FetchContent_Declare(plr-engine
        GIT_REPOSITORY https://github.com/Topxic/plr-engine.git
        GIT_TAG ${PLR_ENGINE_COMMIT})
    FetchContent_MakeAvailable(plr-engine)
    set(PLR_ENGINE_DIR ${plr-engine_SOURCE_DIR})
endif()

find_package(nlohmann_json REQUIRED) # PropertyDefaults.h writes the preset files

add_library(showcase_common INTERFACE)
target_include_directories(showcase_common INTERFACE common)
target_link_libraries(showcase_common INTERFACE plr::plr nlohmann_json::nlohmann_json)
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
        # Recursive: cloud keeps its noise generators in shaders/noise.
        file(GLOB_RECURSE shader_files RELATIVE ${app_dir}/shaders CONFIGURE_DEPENDS
             ${app_dir}/shaders/*.vert ${app_dir}/shaders/*.frag ${app_dir}/shaders/*.comp)
        plr_add_web_shaders(${name} MOUNT /app/shaders
            OUT ${CMAKE_CURRENT_BINARY_DIR}/${name}-web/shaders
            SRC ${app_dir}/shaders INCLUDES ${app_dir}/shaders FILES ${shader_files})
        file(GLOB config_files CONFIGURE_DEPENDS ${app_dir}/config/*)
        set_property(TARGET ${name} APPEND PROPERTY LINK_DEPENDS ${config_files} ${PLR_ENGINE_DIR}/web/shell.html)
        target_link_options(${name} PRIVATE
            "SHELL:--preload-file ${app_dir}/config@/app/config"
            "SHELL:--shell-file ${PLR_ENGINE_DIR}/web/shell.html")
        target_compile_definitions(${name} PRIVATE SHOWCASE_DIR="/app")
        set_target_properties(${name} PROPERTIES SUFFIX ".html")
        # <app>.build-info.json: the showcases and engine commits this bundle was built from.
        add_custom_command(TARGET ${name} POST_BUILD
            COMMAND ${CMAKE_COMMAND}
                -DOUT=$<TARGET_FILE_DIR:${name}>/${name}.build-info.json
                -DAPP=${name}
                -DSOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}
                -DENGINE_DIR=${PLR_ENGINE_DIR}
                -DENGINE_COMMIT=${PLR_ENGINE_COMMIT}
                -DEMSCRIPTEN_VERSION=${EMSCRIPTEN_VERSION}
                -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/WriteBuildInfo.cmake
            VERBATIM)
    else()
        target_compile_definitions(${name} PRIVATE SHOWCASE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/${name}")
    endif()
endfunction()

foreach(app smoke3d smoke2d cloud pathtracer wordspace splat)
    if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${app}/main.cpp)
        add_showcase(${app})
    endif()
endforeach()

if(TARGET pathtracer)
    find_package(stb REQUIRED)
    target_link_libraries(pathtracer PRIVATE stb::stb)
endif()

if(TARGET splat)
    find_package(ZLIB REQUIRED)
    target_link_libraries(splat PRIVATE ZLIB::ZLIB)
    if(EMSCRIPTEN)
        target_link_options(splat PRIVATE "SHELL:-sEXPORTED_RUNTIME_METHODS=ccall,FS,HEAPU8"
            "SHELL:-sEXPORTED_FUNCTIONS=_main,_malloc,_free")
        # splat.make/: the page's part of making a splat, with COLMAP and a video decoder at the versions that
        # package-lock.json pins.
        find_program(NPM npm REQUIRED)
        set(web ${CMAKE_CURRENT_SOURCE_DIR}/splat/web)
        set(packages ${CMAKE_CURRENT_BINARY_DIR}/splat-packages)
        set(make_dir ${CMAKE_CURRENT_BINARY_DIR}/splat.make)
        add_custom_command(OUTPUT ${packages}/installed
            COMMAND ${CMAKE_COMMAND} -E copy ${web}/package.json ${web}/package-lock.json ${packages}
            COMMAND ${CMAKE_COMMAND} -E chdir ${packages} ${NPM} ci --ignore-scripts --no-audit --no-fund
            COMMAND ${CMAKE_COMMAND} -E touch ${packages}/installed
            DEPENDS ${web}/package.json ${web}/package-lock.json VERBATIM)
        file(MAKE_DIRECTORY ${packages})
        set(page ${web}/make.js ${web}/frames.js ${web}/style.css)
        set(colmap ${packages}/node_modules/colmap-wasm)
        add_custom_command(OUTPUT ${make_dir}/copied
            COMMAND ${CMAKE_COMMAND} -E rm -rf ${make_dir}
            COMMAND ${CMAKE_COMMAND} -E make_directory ${make_dir}/colmap
            COMMAND ${CMAKE_COMMAND} -E copy ${page} ${make_dir}
            COMMAND ${CMAKE_COMMAND} -E copy_directory ${colmap}/dist ${make_dir}/colmap/dist
            COMMAND ${CMAKE_COMMAND} -E copy_directory ${colmap}/wasm ${make_dir}/colmap/wasm
            COMMAND ${CMAKE_COMMAND} -E copy ${colmap}/LICENSE ${colmap}/THIRD_PARTY_NOTICES.md ${make_dir}/colmap
            COMMAND ${CMAKE_COMMAND} -E copy ${web}/decode.js ${packages}/decode.js
            COMMAND ${CMAKE_COMMAND} -E chdir ${packages} ${packages}/node_modules/.bin/esbuild decode.js --bundle --minify
                --format=esm --log-level=warning --outfile=${make_dir}/decode.js
            COMMAND ${CMAKE_COMMAND} -E copy ${packages}/node_modules/mediabunny/LICENSE ${make_dir}/LICENSE.mediabunny.txt
            COMMAND ${CMAKE_COMMAND} -E copy ${packages}/node_modules/@hevcjs/core/LICENSE ${make_dir}/LICENSE.hevcjs.txt
            COMMAND ${CMAKE_COMMAND} -E touch ${make_dir}/copied
            DEPENDS ${page} ${web}/decode.js ${packages}/installed VERBATIM)
        add_custom_target(splat_make DEPENDS ${make_dir}/copied)
        add_dependencies(splat splat_make)
    else()
        # Training from the command line. The device comes without a window, straight from the engine's sources.
        add_library(splat_headless INTERFACE)
        target_include_directories(splat_headless INTERFACE splat splat/tools ${PLR_ENGINE_DIR}/src/rhi/opengl)
        target_link_libraries(splat_headless INTERFACE showcase_common ZLIB::ZLIB)
        target_compile_definitions(splat_headless INTERFACE SPLAT_SHADERS="${CMAKE_CURRENT_SOURCE_DIR}/splat/shaders/")
        find_package(stb REQUIRED)
        add_executable(splat_train splat/tools/train.cpp)
        target_link_libraries(splat_train PRIVATE splat_headless stb::stb)
    endif()
endif()

if(EMSCRIPTEN)
    # The similarity search and k-means compare long vectors on the CPU; every browser with WebGPU or
    # WebGL 2 has these instructions.
    target_compile_options(wordspace PRIVATE -msimd128)
endif()

if(SHOWCASES_BUILD_TESTS AND NOT EMSCRIPTEN)
    enable_testing()
    add_subdirectory(tests)
endif()
