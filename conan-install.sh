#!/bin/sh
# Installs dependencies for the desktop presets: ./conan-install.sh [Debug|Release|both]
set -e
export CMAKE_POLICY_VERSION_MINIMUM=3.5 # CMake 4 rejects some older recipes
for t in $( [ "${1:-both}" = both ] && echo "Debug Release" || echo "$1" ); do
    conan install . -of build/conan --lockfile=conan.lock -s build_type="$t" -s compiler.cppstd=20 --build=missing
done
