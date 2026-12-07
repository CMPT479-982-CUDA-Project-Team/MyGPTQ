#include <torch/all.h>
#include <torch/python.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

// v2 for 4-bit: same structure as qmv_v2 in qmv_kernel.cu. One thread per output, split-K over blockIdx.y,
__global__ void qmv4_v2_kernel(const __half* __restrict__ vec, const unsigned int* __restrict__ mat, __half* __restrict__ out,
                               const float* __restrict__ scales, const float* __restrict__ zeros,
                               const __half* __restrict__ bias, float* __restrict__ workspace, int* __restrict__ counter,
                               int K, int N, int k_per_block) {
  int row = blockIdx.x * blockDim.x + threadIdx.x;   // output index = row of mat
  __shared__ bool is_last;  // one value for the whole block

  if (row < N) {
    float scale = scales[row];
    float szero = scale * zeros[row];                // so each weight is scale * code - szero, as in the 3-bit kernels
    float acc = 0.0f;

    int j_start = blockIdx.y * (k_per_block / 8);          // first word of this block's slice of K
    int j_end = j_start + k_per_block / 8;                 // one past the last

    for (int j = j_start; j < j_end; j++) {
      unsigned int w = mat[(size_t)j * N + row];           // 8 codes; mat is (K/8, N), so the warp reads 32 consecutive words
      const __half* v = vec + 8 * j;                       // the 8 inputs they multiply
      // in each byte the high nibble is the even code, the low nibble the odd one
      acc += (scale * float((w >>  4) & 0xF) - szero) * __half2float(v[0]);   // byte 0
      acc += (scale * float((w >>  0) & 0xF) - szero) * __half2float(v[1]);
      acc += (scale * float((w >> 12) & 0xF) - szero) * __half2float(v[2]);   // byte 1
      acc += (scale * float((w >>  8) & 0xF) - szero) * __half2float(v[3]);
      acc += (scale * float((w >> 20) & 0xF) - szero) * __half2float(v[4]);   // byte 2
      acc += (scale * float((w >> 16) & 0xF) - szero) * __half2float(v[5]);
      acc += (scale * float((w >> 28) & 0xF) - szero) * __half2float(v[6]);   // byte 3
      acc += (scale * float((w >> 24) & 0xF) - szero) * __half2float(v[7]);
    }

    atomicAdd(&workspace[row], acc);
  }

  __threadfence();   // my add is visible to every block 
  __syncthreads();   // the whole block has added
  if (threadIdx.x == 0)  // one ticket per block
    is_last = atomicAdd(&counter[blockIdx.x], 1) == gridDim.y - 1;
  __syncthreads();   // everyone sees is_last

  if (is_last && row < N) {  // all K slices of this tile are in workspace
    float sum = atomicExch(&workspace[row], 0.0f);   // read the total and reset it to 0 in one step
    out[row] = __float2half(sum + __half2float(bias[row]));
  }
  if (is_last && threadIdx.x == 0)
    counter[blockIdx.x] = 0;  // reday for the next call
}

void qmv4_v2(torch::Tensor vec, torch::Tensor mat, torch::Tensor out, torch::Tensor scales, torch::Tensor zeros,
             torch::Tensor bias, torch::Tensor workspace, torch::Tensor counter, int threads, int k_per_block) {
  int K = vec.numel(); int N = mat.size(1);  // mat is (K/8, N): columns are outputs
  dim3 grid((N + threads - 1) / threads, K / k_per_block);
  qmv4_v2_kernel<<<grid, threads>>>((const __half*)vec.data_ptr(), (const unsigned int*)mat.data_ptr(), (__half*)out.data_ptr(),
      (const float*)scales.data_ptr(), (const float*)zeros.data_ptr(), (const __half*)bias.data_ptr(),
      (float*)workspace.data_ptr(), (int*)counter.data_ptr(), K, N, k_per_block);
}


// V2_orig for 4-bit: same as qmv_v2_orig (shared blockvec, deq2 lookup table, half2 math, fused bias/relu/residual)
__global__ void qmv4_v2_orig_kernel(const half2* __restrict__ vec, const unsigned int* __restrict__ mat, __half* __restrict__ out,
                              const float* __restrict__ scales, const float* __restrict__ zeros,
                              const __half* __restrict__ bias, float* __restrict__ workspace, int* __restrict__ counter,
                              int K, int N, int k_per_block, bool relu, bool residual) {
  int row = blockIdx.y * blockDim.x + threadIdx.x;   // blockIdx.y = row tile, blockIdx.x = K slice (as in v2_orig)
  __shared__ half2 blockvec[512];                    // this slice's inputs as pairs, k_per_block <= 1024
  __shared__ half2 deq2[256][32];                    // every byte (2 codes) as a half2, one copy per lane (32 KB)
  __shared__ bool is_last;

  for (int j = threadIdx.x; j < k_per_block / 2; j += blockDim.x)
    blockvec[j] = vec[blockIdx.x * (k_per_block / 2) + j];
  int off = threadIdx.x % 32;                        // my lane: I read my own copy of the table (no bank conflicts)
  for (int val = threadIdx.x / 32; val < 256; val += blockDim.x / 32)   // the warps share the 256 rows
    deq2[val][off] = __halves2half2(__int2half_rn(val >> 4), __int2half_rn(val & 0xf));

  half2 scale = __float2half2_rn(scales[row]);
  half2 zero = __float2half2_rn(-scales[row] * zeros[row]);   // zeros is a code here, so zero * scale
  int g = blockIdx.x * (k_per_block / 32);  // my first group of 32 inputs in this slice
  float res = 0.0f;
  __syncthreads();     

  for (int k = 0; k < k_per_block / 2; k += 16) {    // one group = 32 inputs = 16 pairs = 4 words = 1 uint4
    half2 res2 = {};   // half partial sum over 32 inputs, then into float res
    uint4 w;  // the group's 4 words; each load is 32 consecutive words per warp
    w.x = mat[(size_t)(4 * g + 0) * N + row];
    w.y = mat[(size_t)(4 * g + 1) * N + row];
    w.z = mat[(size_t)(4 * g + 2) * N + row];
    w.w = mat[(size_t)(4 * g + 3) * N + row];
    g += 1;

    res2 = __hfma2(__hfma2(deq2[(w.x >>  0) & 0xff][off], scale, zero), blockvec[k +  0], res2);
    res2 = __hfma2(__hfma2(deq2[(w.x >>  8) & 0xff][off], scale, zero), blockvec[k +  1], res2);
    res2 = __hfma2(__hfma2(deq2[(w.x >> 16) & 0xff][off], scale, zero), blockvec[k +  2], res2);
    res2 = __hfma2(__hfma2(deq2[(w.x >> 24) & 0xff][off], scale, zero), blockvec[k +  3], res2);
    res2 = __hfma2(__hfma2(deq2[(w.y >>  0) & 0xff][off], scale, zero), blockvec[k +  4], res2);
    res2 = __hfma2(__hfma2(deq2[(w.y >>  8) & 0xff][off], scale, zero), blockvec[k +  5], res2);
    res2 = __hfma2(__hfma2(deq2[(w.y >> 16) & 0xff][off], scale, zero), blockvec[k +  6], res2);
    res2 = __hfma2(__hfma2(deq2[(w.y >> 24) & 0xff][off], scale, zero), blockvec[k +  7], res2);
    res2 = __hfma2(__hfma2(deq2[(w.z >>  0) & 0xff][off], scale, zero), blockvec[k +  8], res2);
    res2 = __hfma2(__hfma2(deq2[(w.z >>  8) & 0xff][off], scale, zero), blockvec[k +  9], res2);
    res2 = __hfma2(__hfma2(deq2[(w.z >> 16) & 0xff][off], scale, zero), blockvec[k + 10], res2);
    res2 = __hfma2(__hfma2(deq2[(w.z >> 24) & 0xff][off], scale, zero), blockvec[k + 11], res2);
    res2 = __hfma2(__hfma2(deq2[(w.w >>  0) & 0xff][off], scale, zero), blockvec[k + 12], res2);
    res2 = __hfma2(__hfma2(deq2[(w.w >>  8) & 0xff][off], scale, zero), blockvec[k + 13], res2);
    res2 = __hfma2(__hfma2(deq2[(w.w >> 16) & 0xff][off], scale, zero), blockvec[k + 14], res2);
    res2 = __hfma2(__hfma2(deq2[(w.w >> 24) & 0xff][off], scale, zero), blockvec[k + 15], res2);

    res += __half2float(res2.x) + __half2float(res2.y);
  }

  // v2's finishing step; the ticket counter is per row tile = blockIdx.y, and there are gridDim.x slices
  atomicAdd(&workspace[row], res);
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0)
    is_last = atomicAdd(&counter[blockIdx.y], 1) == gridDim.x - 1;
  __syncthreads();

  if (is_last) {
    float sum = atomicExch(&workspace[row], 0.0f) + __half2float(bias[row]);
    if (relu)
      sum = fmaxf(sum, 0.0f);                        // after fc1
    if (residual)
      sum += __half2float(out[row]);                 // out is h, so h = h + (x W + b)
    out[row] = __float2half(sum);
  }

  if (is_last && threadIdx.x == 0)
    counter[blockIdx.y] = 0;
}

void qmv4_v2_orig(torch::Tensor vec, torch::Tensor mat, torch::Tensor out, torch::Tensor scales, torch::Tensor zeros,
            torch::Tensor bias, torch::Tensor workspace, torch::Tensor counter, int threads, int k_per_block, bool relu, bool residual) {
  int K = vec.numel(); int N = mat.size(1);  // mat is (K/8, N): columns are outputs
  dim3 grid(K / k_per_block, N / threads);
  qmv4_v2_orig_kernel<<<grid, threads>>>((const half2*)vec.data_ptr(), (const unsigned int*)mat.data_ptr(), (__half*)out.data_ptr(),
      (const float*)scales.data_ptr(), (const float*)zeros.data_ptr(), (const __half*)bias.data_ptr(),
      (float*)workspace.data_ptr(), (int*)counter.data_ptr(), K, N, k_per_block, relu, residual);
}
