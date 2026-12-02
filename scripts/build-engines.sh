#!/bin/bash
# Builds the two engines from sources/ in this repository, with exactly the options of the builds that ran on the
# server on 2 Dec 2026 (read from their CMakeCache.txt files). Run it on the server as a normal user (for example ai),
# from anywhere inside the clone:
#
#   scripts/build-engines.sh              build both
#   scripts/build-engines.sh llama        only llama.cpp (sources/llama.cpp: the router and the Inkling engine)
#   scripts/build-engines.sh tokenwing    only TokenWing (sources/tokenwing: Qwen3.8-Flash-Next and DeepSeek)
#   scripts/build-engines.sh --dry-run    show the commands without running them
#
# Each build goes into a "build" folder inside its source folder (git ignores it). Running the script again only
# rebuilds what changed. To start from nothing, delete that folder (rm -rf sources/llama.cpp/build) and run it again.
# The first build takes a long time: CUDA and HIP code are compiled for both graphics cards. Output is shown and also
# saved in build/configure.log and build/build.log.
#
# On this branch sources/llama.cpp contains router patch 12, so its llama-server is both the router and the engine
# for Inkling, Qwen 3.6 and Ornith (patch 12 only adds router settings).
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
WHAT=all
DRY=0
for a in "$@"; do
    case "$a" in
        all|llama|tokenwing) WHAT=$a ;;
        --dry-run) DRY=1 ;;
        -h|--help) awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "${BASH_SOURCE[0]}"; exit 0 ;;
        *) echo "unknown argument '$a' (use: all, llama, tokenwing, --dry-run)" >&2; exit 1 ;;
    esac
done
JOBS=${JOBS:-$(nproc 2>/dev/null || echo 8)}

# CUDA and ROCm put their tools on the PATH here; a login shell loads them already, this makes sure.
# (They may use variables that are not set yet, so the strict mode is off while they load.)
set +u
for f in /etc/profile.d/cuda.sh /etc/profile.d/rocm.sh; do
    # shellcheck disable=SC1090
    if [ -f "$f" ]; then source "$f"; fi
done
set -u
export CCACHE_BASEDIR="$REPO"   # compile cache hits even if the clone moves

LLAMA_OPTS=(
    -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=ON
    -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75                # NVIDIA GTX 1660 SUPER
    -DCMAKE_CUDA_FLAGS=-DGGML_CUDA_NO_TURING_MMA -DGGML_CUDA_FORCE_MMQ=ON   # our patch 0007: no tensor-core kernels
    -DGGML_VULKAN=ON                                             # AMD RX 6950 XT
    -DGGML_BLAS=ON -DGGML_BLAS_VENDOR=OpenBLAS
)
TOKENWING_OPTS=(
    -G Ninja
    -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON
    -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF
    -DGGML_HIP=ON -DGPU_TARGETS=gfx1030 -DCMAKE_HIP_ARCHITECTURES=gfx1030 -DROCM_PATH=/usr   # AMD RX 6950 XT
    -DCMAKE_HIP_COMPILER=/usr/lib64/rocm/llvm/bin/clang++
    -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75                # NVIDIA GTX 1660 SUPER
    -DCMAKE_CUDA_FLAGS=-DGGML_CUDA_NO_TURING_MMA -DGGML_CUDA_FORCE_MMQ=ON   # TokenWing patch 0009
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_OPENSSL=OFF
)

run() { # show a command, then run it unless --dry-run
    printf '+ %s\n' "$*"
    [ "$DRY" = 1 ] || "$@"
}

need() {
    local missing=()
    for t in "$@"; do command -v "$t" > /dev/null || missing+=("$t"); done
    if [ ${#missing[@]} -gt 0 ]; then
        echo "missing tools: ${missing[*]} (is /etc/profile.d/cuda.sh or rocm.sh missing?)" >&2
        exit 1
    fi
}

build() { # name source-folder target-or-empty options...
    local name=$1 src="$REPO/sources/$2" target=$3; shift 3
    [ -d "$src" ] || { echo "no $src: is this the router-engine-switching branch, up to date (git pull)?" >&2; exit 1; }
    echo
    echo "=== $name: $src"
    local t0=$SECONDS
    if [ "$DRY" = 1 ]; then
        run cmake -S "$src" -B "$src/build" "$@"
        run cmake --build "$src/build" ${target:+--target "$target"} -j "$JOBS"
        return
    fi
    mkdir -p "$src/build"
    run cmake -S "$src" -B "$src/build" "$@" 2>&1 | tee "$src/build/configure.log"
    run cmake --build "$src/build" ${target:+--target "$target"} -j "$JOBS" 2>&1 | tee "$src/build/build.log"
    echo "=== $name built in $(( (SECONDS - t0) / 60 )) min: $src/build/bin/llama-server"
    "$src/build/bin/llama-server" --version 2>&1 | grep -m1 -i version || true
}

if [ "$DRY" = 0 ]; then
    need cmake git gcc g++
    case "$WHAT" in all|llama) need nvcc glslc ;; esac
    case "$WHAT" in all|tokenwing) need nvcc hipcc ninja ;; esac
fi
echo "repository: $REPO ($(git -C "$REPO" branch --show-current), $(git -C "$REPO" log --oneline -1 | cut -c1-60))"
echo "jobs: $JOBS"

case "$WHAT" in all|llama)     build llama.cpp llama.cpp llama-server "${LLAMA_OPTS[@]}" ;; esac
# TokenWing loads its CPU, CUDA and HIP parts as separate files at start (GGML_BACKEND_DL), so it is built in full
case "$WHAT" in all|tokenwing) build TokenWing tokenwing "" "${TOKENWING_OPTS[@]}" ;; esac

if [ "$DRY" = 0 ]; then
    echo
    echo "Graphics cards each engine sees:"
    case "$WHAT" in all|llama)
        echo "  llama.cpp:"
        VK_DRIVER_FILES=/usr/share/vulkan/icd.d/radeon_icd.x86_64.json \
            "$REPO/sources/llama.cpp/build/bin/llama-server" --list-devices 2>&1 | grep -E '^ *(CUDA|Vulkan|ROCm)[0-9]' | sed 's/^ */    /' || true ;;
    esac
    case "$WHAT" in all|tokenwing)
        echo "  TokenWing:"
        "$REPO/sources/tokenwing/build/bin/llama-server" --list-devices 2>&1 | grep -E '^ *(CUDA|Vulkan|ROCm)[0-9]' | sed 's/^ */    /' || true ;;
    esac
fi
