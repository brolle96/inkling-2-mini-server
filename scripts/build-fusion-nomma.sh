#!/bin/bash
# second build of /ai/llama.cpp-fusion: the same options as build-cuda-vulkan, plus the no-tensor-core switch for the GTX 1660
cd /ai/llama.cpp-fusion || exit 1
export CCACHE_BASEDIR=/ai CCACHE_NOHASHDIR=true
[ -f /etc/profile.d/cuda.sh ] && source /etc/profile.d/cuda.sh
args=()
while IFS= read -r l; do args+=("$l"); done < <(grep -E "^(GGML|LLAMA|BUILD_SHARED_LIBS|CMAKE_BUILD_TYPE|CMAKE_CUDA_ARCHITECTURES|CMAKE_CUDA_COMPILER)[A-Za-z0-9_]*:(BOOL|STRING|UNINITIALIZED|FILEPATH)=" build-cuda-vulkan/CMakeCache.txt \
    | grep -v "=$" | grep -v "GGML_CCACHE_FOUND\|GGML_CUDA_FORCE_MMQ\|CMAKE_BUILD_TYPE\|_FLAGS_" | sed -E 's/^([^:]+):[A-Z]+=(.*)$/-D\1=\2/')
echo "options: ${#args[@]}"
cmake -S . -B build-cuda-vulkan-nomma -DCMAKE_BUILD_TYPE=Release "${args[@]}" -DCMAKE_CUDA_FLAGS=-DGGML_CUDA_NO_TURING_MMA -DGGML_CUDA_FORCE_MMQ=ON > build-cuda-vulkan-nomma.cfg.log 2>&1 || { echo CONFIGFAILED; tail -15 build-cuda-vulkan-nomma.cfg.log; exit 1; }
grep -E "CMAKE_CUDA_FLAGS:|GGML_CUDA_FORCE_MMQ|GGML_NATIVE|GGML_VULKAN:|GGML_CUDA:" build-cuda-vulkan-nomma/CMakeCache.txt
cmake --build build-cuda-vulkan-nomma --target llama-server test-backend-ops -j 20 > build-cuda-vulkan-nomma.build.log 2>&1 && echo BUILDOK || { echo BUILDFAILED; grep -n "error" build-cuda-vulkan-nomma.build.log | head -10; }
ls -la build-cuda-vulkan-nomma/bin/llama-server build-cuda-vulkan-nomma/bin/test-backend-ops 2>&1 | awk '{print $5, $6, $7, $8, $9}'
