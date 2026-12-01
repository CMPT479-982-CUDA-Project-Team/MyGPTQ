#include <torch/all.h>
#include <torch/python.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

__global__ void add_half_kernel(const __half* __restrict__  a, const __half* __restrict__  b, __half* __restrict__  out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    out[i] = __hadd(a[i], b[i]);
}

void add_half(torch::Tensor a, torch::Tensor b, torch::Tensor out, int threads) {
  int n = a.numel();
  add_half_kernel<<<(n + threads - 1) / threads, threads>>>(
      (const __half*)a.data_ptr(), (const __half*)b.data_ptr(), (__half*)out.data_ptr(), n);
}


// v0, one thread per output column
__global__ void qmv_v0_kernel(const __half* __restrict__ vec, const int* __restrict__ mat, float* __restrict__ mul,
                              const float* __restrict__ scales, const float* __restrict__ zeros, int K, int N) {
  int col = blockIdx.x * blockDim.x + threadIdx.x;  
  if (col >= N)
    return;

  float scale = scales[col];
  float zero = zeros[col];
  float acc = 0.0f;
  unsigned int w0, w1, w2;
  for (int g = 0; g < K / 32; g++) {                 // one group = 32 inputs = 3 packed words
    w0 = mat[(3 * g + 0) * N + col];    // consecutive threads read consecutive ints: coalesced
    w1 = mat[(3 * g + 1) * N + col];
    w2 = mat[(3 * g + 2) * N + col];
    const __half* v = vec + 32 * g;                  // the 32 inputs this group multiplies

    acc += (scale * float((w0 >>  0) & 0x7) - zero) * __half2float(v[0]);
    acc += (scale * float((w0 >>  3) & 0x7) - zero) * __half2float(v[1]);
    acc += (scale * float((w0 >>  6) & 0x7) - zero) * __half2float(v[2]);
    acc += (scale * float((w0 >>  9) & 0x7) - zero) * __half2float(v[3]);
    acc += (scale * float((w0 >> 12) & 0x7) - zero) * __half2float(v[4]);
    acc += (scale * float((w0 >> 15) & 0x7) - zero) * __half2float(v[5]);
    acc += (scale * float((w0 >> 18) & 0x7) - zero) * __half2float(v[6]);
    acc += (scale * float((w0 >> 21) & 0x7) - zero) * __half2float(v[7]);
    acc += (scale * float((w0 >> 24) & 0x7) - zero) * __half2float(v[8]);
    acc += (scale * float((w0 >> 27) & 0x7) - zero) * __half2float(v[9]);

    w0 = (w0 >> 30) | ((w1 << 2) & 0x4); 
    w1 >>=1;
    acc += (scale * float(w0 & 0x7) - zero) * __half2float(v[10]);
    acc += (scale * float((w1 >>  0) & 0x7) - zero) * __half2float(v[11]);
    acc += (scale * float((w1 >>  3) & 0x7) - zero) * __half2float(v[12]);
    acc += (scale * float((w1 >>  6) & 0x7) - zero) * __half2float(v[13]);
    acc += (scale * float((w1 >>  9) & 0x7) - zero) * __half2float(v[14]);
    acc += (scale * float((w1 >> 12) & 0x7) - zero) * __half2float(v[15]);
    acc += (scale * float((w1 >> 15) & 0x7) - zero) * __half2float(v[16]);
    acc += (scale * float((w1 >> 18) & 0x7) - zero) * __half2float(v[17]);
    acc += (scale * float((w1 >> 21) & 0x7) - zero) * __half2float(v[18]);
    acc += (scale * float((w1 >> 24) & 0x7) - zero) * __half2float(v[19]);
    acc += (scale * float((w1 >> 27) & 0x7) - zero) * __half2float(v[20]);
    w1 = (w1 >> 30) | ((w2 << 1) & 0x6);
    w2 >>= 2;
    acc += (scale * float(w1 & 0x7) - zero) * __half2float(v[21]);
    acc += (scale * float((w2 >> 0) & 0x7) - zero) * __half2float(v[22]);
    acc += (scale * float((w2 >> 3) & 0x7) - zero) * __half2float(v[23]);
    acc += (scale * float((w2 >> 6) & 0x7) - zero) * __half2float(v[24]);
    acc += (scale * float((w2 >> 9) & 0x7) - zero) * __half2float(v[25]);
    acc += (scale * float((w2 >> 12) & 0x7) - zero) * __half2float(v[26]);
    acc += (scale * float((w2 >> 15) & 0x7) - zero) * __half2float(v[27]);
    acc += (scale * float((w2 >> 18) & 0x7) - zero) * __half2float(v[28]);
    acc += (scale * float((w2 >> 21) & 0x7) - zero) * __half2float(v[29]);
    acc += (scale * float((w2 >> 24) & 0x7) - zero) * __half2float(v[30]);
    acc += (scale * float((w2 >> 27) & 0x7) - zero) * __half2float(v[31]);


  }

  mul[col] += acc; 
}

void qmv_v0(torch::Tensor vec, torch::Tensor mat, torch::Tensor mul, torch::Tensor scales, torch::Tensor zeros,
            int threads) {
  int K = vec.numel();
  int N = mat.size(1);
  qmv_v0_kernel<<<(N + threads - 1) / threads, threads>>>(
      (const __half*)vec.data_ptr(), (const int*)mat.data_ptr(), (float*)mul.data_ptr(),
      (const float*)scales.data_ptr(), (const float*)zeros.data_ptr(), K, N);
}


// v1, split-K: block (bx, by) handles columns [bx*blockDim.x, +blockDim.x) and inputs [by*k_per_block, +k_per_block)
__global__ void qmv_v1_kernel(const __half* __restrict__ vec, const int* __restrict__ mat, float* __restrict__ mul,
                              const float* __restrict__ scales, const float* __restrict__ zeros,
                              int K, int N, int k_per_block) {
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= N)
    return;

  float scale = scales[col];
  float zero = zeros[col];
  float acc = 0.0f;

  int g_start = blockIdx.y * (k_per_block / 32);     // first group of this block's slice of K
  int g_end = g_start + k_per_block / 32;            // one past the last
  unsigned int w0,w1,w2;

  for (int g = g_start; g < g_end; g++) {            // v0 looped over g = 0 .. K/32
    w0 = mat[(3 * g + 0) * N + col];
    w1 = mat[(3 * g + 1) * N + col];
    w2 = mat[(3 * g + 2) * N + col];
    const __half* v = vec + 32 * g;

    acc += (scale * float((w0 >>  0) & 0x7) - zero) * __half2float(v[0]);
    acc += (scale * float((w0 >>  3) & 0x7) - zero) * __half2float(v[1]);
    acc += (scale * float((w0 >>  6) & 0x7) - zero) * __half2float(v[2]);
    acc += (scale * float((w0 >>  9) & 0x7) - zero) * __half2float(v[3]);
    acc += (scale * float((w0 >> 12) & 0x7) - zero) * __half2float(v[4]);
    acc += (scale * float((w0 >> 15) & 0x7) - zero) * __half2float(v[5]);
    acc += (scale * float((w0 >> 18) & 0x7) - zero) * __half2float(v[6]);
    acc += (scale * float((w0 >> 21) & 0x7) - zero) * __half2float(v[7]);
    acc += (scale * float((w0 >> 24) & 0x7) - zero) * __half2float(v[8]);
    acc += (scale * float((w0 >> 27) & 0x7) - zero) * __half2float(v[9]);

    w0 = (w0 >> 30) | ((w1 << 2) & 0x4); 
    w1 >>=1;
    acc += (scale * float(w0 & 0x7) - zero) * __half2float(v[10]);
    acc += (scale * float((w1 >>  0) & 0x7) - zero) * __half2float(v[11]);
    acc += (scale * float((w1 >>  3) & 0x7) - zero) * __half2float(v[12]);
    acc += (scale * float((w1 >>  6) & 0x7) - zero) * __half2float(v[13]);
    acc += (scale * float((w1 >>  9) & 0x7) - zero) * __half2float(v[14]);
    acc += (scale * float((w1 >> 12) & 0x7) - zero) * __half2float(v[15]);
    acc += (scale * float((w1 >> 15) & 0x7) - zero) * __half2float(v[16]);
    acc += (scale * float((w1 >> 18) & 0x7) - zero) * __half2float(v[17]);
    acc += (scale * float((w1 >> 21) & 0x7) - zero) * __half2float(v[18]);
    acc += (scale * float((w1 >> 24) & 0x7) - zero) * __half2float(v[19]);
    acc += (scale * float((w1 >> 27) & 0x7) - zero) * __half2float(v[20]);
    w1 = (w1 >> 30) | ((w2 << 1) & 0x6);
    w2 >>= 2;
    acc += (scale * float(w1 & 0x7) - zero) * __half2float(v[21]);
    acc += (scale * float((w2 >> 0) & 0x7) - zero) * __half2float(v[22]);
    acc += (scale * float((w2 >> 3) & 0x7) - zero) * __half2float(v[23]);
    acc += (scale * float((w2 >> 6) & 0x7) - zero) * __half2float(v[24]);
    acc += (scale * float((w2 >> 9) & 0x7) - zero) * __half2float(v[25]);
    acc += (scale * float((w2 >> 12) & 0x7) - zero) * __half2float(v[26]);
    acc += (scale * float((w2 >> 15) & 0x7) - zero) * __half2float(v[27]);
    acc += (scale * float((w2 >> 18) & 0x7) - zero) * __half2float(v[28]);
    acc += (scale * float((w2 >> 21) & 0x7) - zero) * __half2float(v[29]);
    acc += (scale * float((w2 >> 24) & 0x7) - zero) * __half2float(v[30]);
    acc += (scale * float((w2 >> 27) & 0x7) - zero) * __half2float(v[31]);
  
  }

  atomicAdd(&mul[col], acc);
}

void qmv_v1(torch::Tensor vec, torch::Tensor mat, torch::Tensor mul, torch::Tensor scales, torch::Tensor zeros,
            int threads, int k_per_block) {
  int K = vec.numel(); int N = mat.size(1);
  dim3 grid((N + threads - 1) / threads, K / k_per_block);
  qmv_v1_kernel<<<grid, threads>>>((const __half*)vec.data_ptr(), (const int*)mat.data_ptr(),
      (float*)mul.data_ptr(), (const float*)scales.data_ptr(), (const float*)zeros.data_ptr(), K, N, k_per_block);
}