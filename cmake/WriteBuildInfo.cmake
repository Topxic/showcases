# Writes <OUT>: which commits a web build was made from. Run at build time (cmake -P), after each
# link, so it always describes the bundle next to it. The portfolio site copies it with the demo
# (scripts/sync-demos.mjs) and shows the commits on the showcase page.
# Inputs: OUT, APP, SOURCE_DIR (showcases), ENGINE_DIR, ENGINE_COMMIT (pinned, may be empty),
#         EMSCRIPTEN_VERSION.
function(git_head dir out)
    execute_process(COMMAND git -C ${dir} rev-parse HEAD
        OUTPUT_VARIABLE sha OUTPUT_STRIP_TRAILING_WHITESPACE RESULT_VARIABLE rc ERROR_QUIET)
    if(NOT rc EQUAL 0)
        set(sha "unknown")
    endif()
    execute_process(COMMAND git -C ${dir} status --porcelain --untracked-files=no
        OUTPUT_VARIABLE changes OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    set(${out} ${sha} PARENT_SCOPE)
    if(changes)
        set(${out}_DIRTY true PARENT_SCOPE)
    else()
        set(${out}_DIRTY false PARENT_SCOPE)
    endif()
endfunction()

git_head(${SOURCE_DIR} showcases)
git_head(${ENGINE_DIR} engine)
if(engine STREQUAL "unknown" AND ENGINE_COMMIT)
    set(engine ${ENGINE_COMMIT})
endif()
set(backends "\"webgpu\", \"webgl2\"")
if(APP STREQUAL "smoke3d") # AppConfig::requiresCompute
    set(backends "\"webgpu\"")
endif()
string(TIMESTAMP built "%Y-%m-%dT%H:%M:%SZ" UTC)
file(WRITE ${OUT} "{
  \"app\": \"${APP}\",
  \"showcasesCommit\": \"${showcases}\",
  \"showcasesDirty\": ${showcases_DIRTY},
  \"engineCommit\": \"${engine}\",
  \"engineDirty\": ${engine_DIRTY},
  \"backends\": [${backends}],
  \"emscripten\": \"${EMSCRIPTEN_VERSION}\",
  \"builtAt\": \"${built}\"
}
")
