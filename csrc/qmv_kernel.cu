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

// v2, building on V1 but then making thread0 responsible for bias overwritting
__global__ void qmv_v2_kernel(const __half* __restrict__ vec, const int* __restrict__ mat, __half* __restrict__ out,
                              const float* __restrict__ scales, const float* __restrict__ zeros,
                              const __half* __restrict__ bias, float* __restrict__ workspace, int* __restrict__ counter,
                              int K, int N, int k_per_block) {
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  __shared__ bool is_last;  // one value for the whole block

  if (col < N) {  
    float scale = scales[col];
    float zero = zeros[col];
    float acc = 0.0f;

    int g_start = blockIdx.y * (k_per_block / 32);   // first group of this block's slice of K
    int g_end = g_start + k_per_block / 32;          // one past the last

    for (int g = g_start; g < g_end; g++) {          // one group = 32 inputs = 3 packed words
      unsigned int w0 = mat[(3 * g + 0) * N + col];
      unsigned int w1 = mat[(3 * g + 1) * N + col];
      unsigned int w2 = mat[(3 * g + 2) * N + col];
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

      w0 = (w0 >> 30) | ((w1 << 2) & 0x4);           // code 10: bits 30-31 of w0 + bit 0 of w1
      w1 >>= 1;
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

      w1 = (w1 >> 30) | ((w2 << 1) & 0x6);           // code 21: bit 31 of w1 + bits 0-1 of w2
      w2 >>= 2;
      acc += (scale * float(w1 & 0x7) - zero) * __half2float(v[21]);
      acc += (scale * float((w2 >>  0) & 0x7) - zero) * __half2float(v[22]);
      acc += (scale * float((w2 >>  3) & 0x7) - zero) * __half2float(v[23]);
      acc += (scale * float((w2 >>  6) & 0x7) - zero) * __half2float(v[24]);
      acc += (scale * float((w2 >>  9) & 0x7) - zero) * __half2float(v[25]);
      acc += (scale * float((w2 >> 12) & 0x7) - zero) * __half2float(v[26]);
      acc += (scale * float((w2 >> 15) & 0x7) - zero) * __half2float(v[27]);
      acc += (scale * float((w2 >> 18) & 0x7) - zero) * __half2float(v[28]);
      acc += (scale * float((w2 >> 21) & 0x7) - zero) * __half2float(v[29]);
      acc += (scale * float((w2 >> 24) & 0x7) - zero) * __half2float(v[30]);
      acc += (scale * float((w2 >> 27) & 0x7) - zero) * __half2float(v[31]);
    }

    atomicAdd(&workspace[col], acc);
  }

  __threadfence();   // my add is visible to every block before I take a ticket
  __syncthreads();  // the whole block has added
  if (threadIdx.x == 0)  // one ticket per block
    is_last = atomicAdd(&counter[blockIdx.x], 1) == gridDim.y - 1;
  __syncthreads();   // everyone sees is_last

  if (is_last && col < N) {// all K slices of this tile are in workspace
    float sum = atomicExch(&workspace[col], 0.0f);   // read the total and reset it to 0 in one step
    out[col] = __float2half(sum + __half2float(bias[col]));
  }
  if (is_last && threadIdx.x == 0)
    counter[blockIdx.x] = 0;                         // ready for the next call
}

void qmv_v2(torch::Tensor vec, torch::Tensor mat, torch::Tensor out, torch::Tensor scales, torch::Tensor zeros,
            torch::Tensor bias, torch::Tensor workspace, torch::Tensor counter, int threads, int k_per_block) {
  int K = vec.numel(); int N = mat.size(1);
  dim3 grid((N + threads - 1) / threads, K / k_per_block);
  qmv_v2_kernel<<<grid, threads>>>((const __half*)vec.data_ptr(), (const int*)mat.data_ptr(), (__half*)out.data_ptr(),
      (const float*)scales.data_ptr(), (const float*)zeros.data_ptr(), (const __half*)bias.data_ptr(),
      (float*)workspace.data_ptr(), (int*)counter.data_ptr(), K, N, k_per_block);
}

// V2_orig is the same as orig_faster kernel but with the bias fused instead of copied inside the ouput!
__global__ void qmv_v2_orig_kernel(const half2* __restrict__ vec, const int* __restrict__ mat, __half* __restrict__ out,
                              const float* __restrict__ scales, const float* __restrict__ zeros,
                              const __half* __restrict__ bias, float* __restrict__ workspace, int* __restrict__ counter,
                              int N, int k_per_block, bool relu, bool residual) {
  int col = blockIdx.y * blockDim.x + threadIdx.x;   // blockIdx.y = column tile, blockIdx.x = K slice (as in orig)
  __shared__ half2 blockvec[512];                    // this slice's inputs as pairs, k_per_block <= 1024
  __shared__ half2 deq2[64][32];                     // every 6-bit pattern (2 codes) as a half2, one copy per lane
  __shared__ bool is_last;

  for (int j = threadIdx.x; j < k_per_block / 2; j += blockDim.x)
    blockvec[j] = vec[blockIdx.x * (k_per_block / 2) + j];
  int off = threadIdx.x % 32;                        // my lane: I read my own copy of the table (no bank conflicts)
  for (int val = threadIdx.x / 32; val < 64; val += blockDim.x / 32)   // the warps share the 64 rows
    deq2[val][off] = __halves2half2(__int2half_rn(val & 0x7), __int2half_rn(val >> 3));

  half2 scale = __float2half2_rn(scales[col]);
  half2 zero = __float2half2_rn(-zeros[col]);
  int i = N * (3 * k_per_block / 32) * blockIdx.x + col;   // my first packed word
  float res = 0.0f;
  __syncthreads();                                   // blockvec and deq2 are ready

  for (int k = 0; k < k_per_block / 2; k += 16) {    // one group = 32 inputs = 16 pairs = 3 words
    half2 res2 = {};                                 // half partial sum over 32 inputs, then into float res
    unsigned int w0 = mat[i];
    unsigned int w1 = mat[i + N];
    unsigned int w2 = mat[i + 2 * N];
    i += 3 * N;

    res2 = __hfma2(__hfma2(deq2[(w0 >>  0) & 0x3f][off], scale, zero), blockvec[k +  0], res2);
    res2 = __hfma2(__hfma2(deq2[(w0 >>  6) & 0x3f][off], scale, zero), blockvec[k +  1], res2);
    res2 = __hfma2(__hfma2(deq2[(w0 >> 12) & 0x3f][off], scale, zero), blockvec[k +  2], res2);
    res2 = __hfma2(__hfma2(deq2[(w0 >> 18) & 0x3f][off], scale, zero), blockvec[k +  3], res2);
    res2 = __hfma2(__hfma2(deq2[(w0 >> 24) & 0x3f][off], scale, zero), blockvec[k +  4], res2);
    unsigned int t = (w0 >> 30) | ((w1 << 2) & 0x3c);          // codes 10, 11: 2 bits of w0 + 4 bits of w1
    res2 = __hfma2(__hfma2(deq2[t][off], scale, zero), blockvec[k + 5], res2);
    w1 >>= 4;
    res2 = __hfma2(__hfma2(deq2[(w1 >>  0) & 0x3f][off], scale, zero), blockvec[k +  6], res2);
    res2 = __hfma2(__hfma2(deq2[(w1 >>  6) & 0x3f][off], scale, zero), blockvec[k +  7], res2);
    res2 = __hfma2(__hfma2(deq2[(w1 >> 12) & 0x3f][off], scale, zero), blockvec[k +  8], res2);
    res2 = __hfma2(__hfma2(deq2[(w1 >> 18) & 0x3f][off], scale, zero), blockvec[k +  9], res2);
    t = (w1 >> 24) | ((w2 << 4) & 0x30);                        // codes 20, 21: 4 bits of w1 + 2 bits of w2
    res2 = __hfma2(__hfma2(deq2[t][off], scale, zero), blockvec[k + 10], res2);
    w2 >>= 2;
    res2 = __hfma2(__hfma2(deq2[(w2 >>  0) & 0x3f][off], scale, zero), blockvec[k + 11], res2);
    res2 = __hfma2(__hfma2(deq2[(w2 >>  6) & 0x3f][off], scale, zero), blockvec[k + 12], res2);
    res2 = __hfma2(__hfma2(deq2[(w2 >> 12) & 0x3f][off], scale, zero), blockvec[k + 13], res2);
    res2 = __hfma2(__hfma2(deq2[(w2 >> 18) & 0x3f][off], scale, zero), blockvec[k + 14], res2);
    res2 = __hfma2(__hfma2(deq2[(w2 >> 24) & 0x3f][off], scale, zero), blockvec[k + 15], res2);

    res += __half2float(res2.x) + __half2float(res2.y);
  }

  // v2's finishing step; here the ticket counter is per column tile = blockIdx.y, and there are gridDim.x slices
  atomicAdd(&workspace[col], res);
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0)
    is_last = atomicAdd(&counter[blockIdx.y], 1) == gridDim.x - 1;
  __syncthreads();

  if (is_last) {
    float sum = atomicExch(&workspace[col], 0.0f) + __half2float(bias[col]);
    if (relu)
      sum = fmaxf(sum, 0.0f);                        // after fc1
    if (residual)
      sum += __half2float(out[col]);                 // out is h, so h = h + (x W + b)
    out[col] = __float2half(sum);
  }

  if (is_last && threadIdx.x == 0)
    counter[blockIdx.y] = 0;
}

void qmv_v2_orig(torch::Tensor vec, torch::Tensor mat, torch::Tensor out, torch::Tensor scales, torch::Tensor zeros,
            torch::Tensor bias, torch::Tensor workspace, torch::Tensor counter, int threads, int k_per_block, bool relu, bool residual) {
  int K = vec.numel(); int N = mat.size(1);
  dim3 grid(K / k_per_block, N / threads);
  qmv_v2_orig_kernel<<<grid, threads>>>((const half2*)vec.data_ptr(), (const int*)mat.data_ptr(), (__half*)out.data_ptr(),
      (const float*)scales.data_ptr(), (const float*)zeros.data_ptr(), (const __half*)bias.data_ptr(),
      (float*)workspace.data_ptr(), (int*)counter.data_ptr(), N, k_per_block, relu, residual);
}