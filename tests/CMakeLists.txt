# Showcase tests (desktop): every shader through GLSL 430 and WGSL, and each app's rendered frame
# against a golden image. Run under Xvfb with Mesa llvmpipe, as CI does:
#   LIBGL_ALWAYS_SOFTWARE=1 xvfb-run -a -s "-screen 0 1280x720x24" ctest --preset desktop-release
# After an intended visual change: PLR_UPDATE_GOLDEN=1 ... ctest -L render, then commit tests/golden.

foreach(app smoke3d smoke2d cloud pathtracer wordspace splat)
    set(dir ${PROJECT_SOURCE_DIR}/${app}/shaders)
    file(GLOB_RECURSE shaders RELATIVE ${dir} CONFIGURE_DEPENDS ${dir}/*.vert ${dir}/*.frag ${dir}/*.comp)
    plr_add_shader_check(${app} SRC ${dir} INCLUDES ${dir} FILES ${shaders})
endforeach()

# The word file, the similarity search and the clustering, without a window.
add_executable(wordspace_tests wordspace_tests.cpp)
target_include_directories(wordspace_tests PRIVATE ${PROJECT_SOURCE_DIR}/wordspace)
target_link_libraries(wordspace_tests PRIVATE showcase_common)
target_compile_definitions(wordspace_tests PRIVATE WORDS_FILE="${PROJECT_SOURCE_DIR}/wordspace/config/words.bin")
add_test(NAME wordspace_tests COMMAND wordspace_tests)

# The SPZ files and the order of the splats, without a window.
add_executable(splat_tests splat_tests.cpp)
target_include_directories(splat_tests PRIVATE ${PROJECT_SOURCE_DIR}/splat)
target_link_libraries(splat_tests PRIVATE showcase_common ZLIB::ZLIB)
target_compile_definitions(splat_tests PRIVATE SAMPLE_FILE="${PROJECT_SOURCE_DIR}/splat/config/sample.spz")
add_test(NAME splat_tests COMMAND splat_tests)

add_executable(splat_train_tests splat_train_tests.cpp)
target_link_libraries(splat_train_tests PRIVATE splat_headless)
add_test(NAME splat_train_tests COMMAND splat_train_tests)
set_tests_properties(splat_train_tests PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

# The shapes, places and thickness of the clouds, without a window.
add_executable(cloud_tests cloud_tests.cpp)
target_include_directories(cloud_tests PRIVATE ${PROJECT_SOURCE_DIR}/cloud)
target_link_libraries(cloud_tests PRIVATE showcase_common)
add_test(NAME cloud_tests COMMAND cloud_tests)

# The obstacles of smoke2d, without a window.
add_executable(smoke2d_tests smoke2d_tests.cpp)
target_include_directories(smoke2d_tests PRIVATE ${PROJECT_SOURCE_DIR}/smoke2d)
target_link_libraries(smoke2d_tests PRIVATE showcase_common)
add_test(NAME smoke2d_tests COMMAND smoke2d_tests)

# Frame numbers: enough solver steps to exercise every pass, two full tile cycles of the path
# tracer (one tile per frame), while a run stays under ~20 s on a software renderer. The fixed frame time
# (PLR_FIXED_DT) makes animation and simulation deterministic. The quality is fixed too, else the
# software renderer would get the low one.
set(golden ${CMAKE_CURRENT_SOURCE_DIR}/golden)
# In smoke2d the smoke reaches the first rotors by then; the low quality gets it there in time.
plr_add_render_test(smoke2d APP smoke2d FRAME 300 GOLDEN_DIR ${golden}
    ENVIRONMENT PLR_QUALITY=low TIMEOUT 300)
plr_add_render_test(smoke3d APP smoke3d FRAME 60 GOLDEN_DIR ${golden}
    ENVIRONMENT PLR_QUALITY=high TIMEOUT 300)
plr_add_render_test(cloud APP cloud FRAME 3 GOLDEN_DIR ${golden}
    ENVIRONMENT PLR_QUALITY=high TIMEOUT 300)
plr_add_render_test(pathtracer APP pathtracer FRAME 40 GOLDEN_DIR ${golden}
    ENVIRONMENT PLR_QUALITY=medium TIMEOUT 300)
# Right after the image restarted, which is what every frame of a camera move is: the preview has to
# show the whole scene, not only the first tile.
plr_add_render_test(pathtracer-preview APP pathtracer FRAME 2 GOLDEN_DIR ${golden}
    ENVIRONMENT PLR_QUALITY=medium TIMEOUT 300)
# Frame 400: the clusters have settled and all colours have arrived.
plr_add_render_test(wordspace APP wordspace FRAME 400 GOLDEN_DIR ${golden}
    ENVIRONMENT PLR_QUALITY=high TIMEOUT 300)
plr_add_render_test(splat APP splat FRAME 3 GOLDEN_DIR ${golden}
    ENVIRONMENT PLR_QUALITY=high TIMEOUT 300)
# Without reflections, which are left out where there are no compute shaders. The fragment run below
# draws the same, sorted on the CPU instead of the GPU.
plr_add_render_test(splat-low APP splat FRAME 3 GOLDEN_DIR ${golden}
    ENVIRONMENT PLR_QUALITY=low TIMEOUT 300)
plr_add_render_test(splat-fragment APP splat FRAME 3 GOLDEN_DIR ${golden}
    REFERENCE splat-low ENVIRONMENT PLR_NO_COMPUTE=1 PLR_QUALITY=low TIMEOUT 300)

# The same pictures without compute shaders, the way the web demos draw them on WebGL 2.
foreach(run smoke2d:300:low cloud:3:high pathtracer:40:medium)
    string(REPLACE ":" ";" run ${run})
    list(GET run 0 app)
    list(GET run 1 frame)
    list(GET run 2 quality)
    plr_add_render_test(${app}-fragment APP ${app} FRAME ${frame} GOLDEN_DIR ${golden} REFERENCE ${app}
        ENVIRONMENT PLR_NO_COMPUTE=1 PLR_QUALITY=${quality} TIMEOUT 300)
endforeach()
plr_add_render_test(pathtracer-preview-fragment APP pathtracer FRAME 2 GOLDEN_DIR ${golden}
    REFERENCE pathtracer-preview ENVIRONMENT PLR_NO_COMPUTE=1 PLR_QUALITY=medium TIMEOUT 300)
