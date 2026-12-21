#!/bin/sh
# Dependencies for the web build. Needs an activated emsdk (EMSDK set): source emsdk_env.sh first.
set -e
: "${EMSDK:?source emsdk_env.sh first}"
export CMAKE_POLICY_VERSION_MINIMUM=3.5 # CMake 4 rejects some older recipes
conan install . -of build/conan-web --lockfile=conan.lock -pr:h profiles/emscripten -pr:b default \
    -s build_type=Release --build=missing
# Conan adds its generated preset to CMakeUserPresets.json; its name clashes with the desktop one.
python3 - <<'PY'
import json
p = 'CMakeUserPresets.json'
try:
    d = json.load(open(p))
    d['include'] = [i for i in d.get('include', []) if 'conan-web' not in i]
    json.dump(d, open(p, 'w'), indent=4)
except FileNotFoundError:
    pass
PY
