#!/bin/bash
set -e
source /etc/profile.d/cuda.sh
source /etc/profile.d/rocm.sh
cd /ai/llama.cpp
rm -rf build

COMMON="-DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_BLAS=ON -DGGML_BLAS_VENDOR=OpenBLAS"

echo "===== [1/4] build-cuda-vulkan ====="
cmake -B build-cuda-vulkan $COMMON -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DGGML_VULKAN=ON
cmake --build build-cuda-vulkan --config Release -j20 --target llama-server

echo "===== [2/4] build-cuda ====="
cmake -B build-cuda $COMMON -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build-cuda --config Release -j20 --target llama-server

echo "===== [3/4] build-vulkan ====="
cmake -B build-vulkan $COMMON -DGGML_VULKAN=ON
cmake --build build-vulkan --config Release -j20 --target llama-server

echo "===== [4/4] build-hip ====="
cmake -B build-hip $COMMON -DGGML_HIP=ON -DROCM_PATH=/usr -DCMAKE_HIP_ARCHITECTURES=gfx1030
cmake --build build-hip --config Release -j20 --target llama-server

echo "===== ALL BUILDS DONE ====="
for d in build-cuda-vulkan build-cuda build-vulkan build-hip; do
  ls -la $d/bin/llama-server
done
