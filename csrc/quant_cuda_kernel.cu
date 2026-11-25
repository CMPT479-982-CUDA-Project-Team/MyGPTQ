// CUDA kernels for quant_cuda. Bindings are in quant_cuda.cpp.
// Include ATen (not torch/extension.h) in .cu files: keeps Python/pybind headers out of nvcc.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <cstdint>

// One thread per packed byte -> two output codes.
__global__ void unpack_4bit_kernel(const uint8_t* __restrict__ packed, uint8_t* __restrict__ out,
                                   int64_t n_packed) {
  int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  if (i >= n_packed) return;
  uint8_t b = packed[i];
  // Row-major [rows, cols/2] -> [rows, cols]: packed index i maps to output 2i, 2i+1.
  out[2 * i] = b >> 4;
  out[2 * i + 1] = b & 0x0F;
}

void unpack_4bit_cuda(const at::Tensor& packed, at::Tensor& out) {
  const at::cuda::OptionalCUDAGuard guard(packed.device());
  const int64_t n = packed.numel();
  if (n == 0) return;
  constexpr int threads = 256;
  const int64_t blocks = (n + threads - 1) / threads;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  unpack_4bit_kernel<<<blocks, threads, 0, stream>>>(packed.data_ptr<uint8_t>(), out.data_ptr<uint8_t>(), n);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
