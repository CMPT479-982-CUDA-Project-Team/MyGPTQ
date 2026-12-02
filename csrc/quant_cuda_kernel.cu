// CUDA kernels for quant_cuda. Bindings are in quant_cuda.cpp.
// Include ATen (not torch/extension.h) in .cu files: keeps Python/pybind headers out of nvcc.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <cstdint>
#include <cuda_fp16.h>

// One thread per packed byte -> two output codes.
__global__ void unpack_4bit_kernel(const uint8_t* packed, uint8_t* out, int64_t n_packed)
{
    int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (i >= n_packed) return;
    uint8_t b = packed[i];
    // Row-major [rows, cols/2] -> [rows, cols]: packed index i maps to output 2i, 2i+1.
    out[2 * i] = b >> 4;
    out[2 * i + 1] = b & 0x0F;
}

void unpack_4bit_cuda(const at::Tensor& packed, at::Tensor& out)
{
    const at::cuda::OptionalCUDAGuard guard(packed.device());
    const int64_t n = packed.numel();
    if (n == 0) return;
    constexpr int threads = 256;
    const int64_t blocks = (n + threads - 1) / threads;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    unpack_4bit_kernel<<<blocks, threads, 0, stream>>>(packed.data_ptr<uint8_t>(), out.data_ptr<uint8_t>(), n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// One thread per packed byte -> two fp16 weights, scale * (code - zero) with the column's group (g_idx).
// Same fp32 math as QuantizedWeight.dequantize(), then rounded to fp16, so the result is bit-identical to
// dequantize().to(torch.half) without the [rows, cols] uint8 / fp32 temporaries.
__global__ void dequant_4bit_half_kernel(const uint8_t* packed, const float* scales, const float* zeros,
                                         const int64_t* g_idx, __half* out, int64_t n_packed, int64_t n_cols,
                                         int64_t n_groups)
{
    int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (i >= n_packed) return;
    uint8_t b = packed[i];
    int64_t row = (2 * i) / n_cols;
    int64_t col = (2 * i) % n_cols; // even column; the odd one is col + 1 (n_cols is even)
    int64_t even_param = row * n_groups + g_idx[col];
    int64_t odd_param = row * n_groups + g_idx[col + 1];
    out[2 * i] = __float2half(scales[even_param] * (static_cast<float>(b >> 4) - zeros[even_param]));
    out[2 * i + 1] = __float2half(scales[odd_param] * (static_cast<float>(b & 0x0F) - zeros[odd_param]));
}

void dequant_4bit_half_cuda(const at::Tensor& packed, const at::Tensor& scales, const at::Tensor& zeros,
                            const at::Tensor& g_idx, at::Tensor& out)
{
    const at::cuda::OptionalCUDAGuard guard(packed.device());
    const int64_t n = packed.numel();
    if (n == 0) return;
    constexpr int threads = 256;
    const int64_t blocks = (n + threads - 1) / threads;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    dequant_4bit_half_kernel<<<blocks, threads, 0, stream>>>(packed.data_ptr<uint8_t>(), scales.data_ptr<float>(),
        zeros.data_ptr<float>(), g_idx.data_ptr<int64_t>(), reinterpret_cast<__half*>(out.data_ptr<at::Half>()), n,
        out.size(1), scales.size(1));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

__device__ __forceinline__ float clamp(float x, float minVal, float maxVal)
{
    return fminf(fmaxf(x, minVal), maxVal);
}

// first GPTQ quantization kernel, output unpacked weights
// group size must be GPTQ_LAZY_BATCH_SIZE (128) when groups are enabled
// always use 1d block size 128 (= GPTQ_LAZY_BATCH_SIZE, so the group reduction has one value per thread)
#define GPTQ_BLOCK_SIZE 128
#define GPTQ_LAZY_BATCH_SIZE 128
#define MAXQ_4BIT 15.0f
#define WARP_SIZE 32

static_assert(GPTQ_BLOCK_SIZE == GPTQ_LAZY_BATCH_SIZE, "group reduction assumes one batch column per thread");

// min and max over a warp, result valid at lane 0
__device__ __forceinline__ void warp_reduce_min_max(float& min_val, float& max_val)
{
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2)
    {
        min_val = fminf(min_val, __shfl_down_sync(0xffffffff, min_val, offset));
        max_val = fmaxf(max_val, __shfl_down_sync(0xffffffff, max_val, offset));
    }
}

// min and max over the whole block (GPTQ_BLOCK_SIZE threads), result valid at thread 0
// must be called by all threads of the block (contains __syncthreads)
__device__ __forceinline__ void block_reduce_min_max(float& min_val, float& max_val)
{
    constexpr int warp_count = GPTQ_BLOCK_SIZE / WARP_SIZE;
    __shared__ float warp_min[warp_count];
    __shared__ float warp_max[warp_count];
    int lane = threadIdx.x % WARP_SIZE;
    int warp_id = threadIdx.x / WARP_SIZE;
    // step 1: reduce inside each warp
    warp_reduce_min_max(min_val, max_val);
    if (lane == 0)
    {
        warp_min[warp_id] = min_val;
        warp_max[warp_id] = max_val;
    }
    __syncthreads();
    // step 2: the first warp reduces the per-warp results
    if (warp_id == 0)
    {
        // 0 is a neutral padding value here because the quantization range always includes 0
        min_val = lane < warp_count ? warp_min[lane] : 0.0f;
        max_val = lane < warp_count ? warp_max[lane] : 0.0f;
        warp_reduce_min_max(min_val, max_val);
    }
}

// enable_groups = false: scales and zeros are inputs, [n_rows] (one grid per row, from Quantizer.find_params)
// enable_groups = true: scales and zeros are outputs, [n_rows, gptq_batch_phase_count] (one grid per 128 columns),
//                       fitted at the start of each batch like gptq_core.Quantizer.find_params
// symmetric: only used by the group grid fitting (enable_groups = true). Without groups, symmetric grids
//            come from Quantizer(bits, sym=True) in Python and need nothing special in the kernel.
template <bool enable_groups>
__global__ void gptq_quant_4bit_kernel_v0(float* weight, float* scales,
                                          float* zeros, const float* h_inv, float* err, uint8_t* qweight, int* counter,
                                          int64_t n_rows, int64_t n_cols, bool symmetric/*, int64_t n_cols_per_group*/)
{
    int gptq_batch_phase_count = (n_cols + GPTQ_LAZY_BATCH_SIZE - 1) / GPTQ_LAZY_BATCH_SIZE;
    int target_row = blockIdx.x;
    for (int batch_phase = 0; batch_phase < gptq_batch_phase_count; batch_phase++)
    {
        int batch_col_start = batch_phase * GPTQ_LAZY_BATCH_SIZE;
        // index of the quantization grid used by this batch
        int grid_idx = enable_groups ? gptq_batch_phase_count * target_row + batch_phase : target_row;
        if constexpr (enable_groups)
        {
            // Step 0: fit the quantization grid of the current group (= batch), one batch column per thread.
            // The weights already include the lazy updates of all previous batches, same as gptq_core.
            int cur_fit_col = batch_col_start + threadIdx.x;
            // columns past n_cols (last partial group) use 0, which doesn't change the range (it always includes 0)
            float batch_min = cur_fit_col < n_cols ? weight[n_cols * target_row + cur_fit_col] : 0.0f;
            float batch_max = batch_min;
            block_reduce_min_max(batch_min, batch_max);
            if (threadIdx.x == 0)
            {
                // same as gptq_core.Quantizer.find_params
                float x_min = fminf(batch_min, 0.0f);
                float x_max = fmaxf(batch_max, 0.0f);
                if (symmetric)
                {
                    // range symmetric around 0
                    x_max = fmaxf(fabsf(x_min), x_max);
                    if (x_min < 0.0f)
                        x_min = -x_max;
                }
                if (x_min == 0.0f && x_max == 0.0f)
                {
                    x_min = -1.0f;
                    x_max = 1.0f;
                }
                // PyTorch computes tensor / scalar as tensor * (1 / scalar), so do the same to get bit-identical
                // scales (matters for symmetric grids: the extreme weight lands exactly on the -7.5 rounding tie)
                float scale = __fmul_rn(x_max - x_min, 1.0f / MAXQ_4BIT);
                // symmetric: zero point fixed at the middle code, (maxq + 1) / 2
                float zero = symmetric ? (MAXQ_4BIT + 1.0f) / 2.0f : rintf(__fdiv_rn(-x_min, scale));
                // only thread 0 uses them (Step 1), so no sync is needed before reading them back
                scales[grid_idx] = scale;
                zeros[grid_idx] = zero;
            }
        }
        for (int i = 0; i < GPTQ_LAZY_BATCH_SIZE; ++i)
        {
            int cur_q_col = batch_col_start + i;
            if (cur_q_col < n_cols)
            {
                // Step 1: quantize a single column (1 block only uses 1 thread)
                // TODO: add coarsening so that one block handles multiple rows
                if (threadIdx.x == 0 && target_row < n_rows)
                {
                    int q_elem_idx = n_cols * target_row + cur_q_col;
                    float unquantized = weight[q_elem_idx];
                    // quantize column
                    float scale = scales[grid_idx];
                    float zero = zeros[grid_idx];
                    float quantized = clamp(rintf(__fdiv_rn(unquantized, scale)) + zero, 0.0f, MAXQ_4BIT);
                    qweight[q_elem_idx] = static_cast<uint8_t>(quantized);
                    // quantization error
                    float dequantized = (quantized - zero) * scale;
                    int err_idx = GPTQ_LAZY_BATCH_SIZE * target_row + i;
                    err[err_idx] = (unquantized - dequantized) / h_inv[n_cols * cur_q_col + cur_q_col];
                }
            }
            __syncthreads();
            if (cur_q_col < n_cols)
            {
                // Step 2: use the first GPTQ_LAZY_BATCH_SIZE threads to updates weights in columns [cur_q_col, batch_col_start+GPTQ_LAZY_BATCH_SIZE-1], for all rows
                int cur_update_col = batch_col_start + threadIdx.x;
                if (cur_update_col >= cur_q_col && cur_update_col < n_cols && threadIdx.x < GPTQ_LAZY_BATCH_SIZE &&
                    target_row < n_rows)
                {
                    int weight_elem_idx = n_cols * target_row + cur_update_col;
                    float old_weight = weight[weight_elem_idx];
                    float err_val = err[GPTQ_LAZY_BATCH_SIZE * target_row + i];
                    float h_inv_val = h_inv[n_cols * cur_q_col + cur_update_col];
                    float new_weight = old_weight - err_val * h_inv_val;
                    weight[weight_elem_idx] = new_weight;
                }
            }
            __syncthreads();
        }
        // Step 3: update all remaining weights (columns to the right of the current batch)
        if (target_row < n_rows)
        {
            for (int cur_update_col = batch_col_start + GPTQ_LAZY_BATCH_SIZE + threadIdx.x; cur_update_col < n_cols; cur_update_col += blockDim.x)
            {
                int weight_elem_idx = n_cols * target_row + cur_update_col;
                float old_weight = weight[weight_elem_idx];
                // need to mult(dot product) row target_row of err and 
                // col (cur_update_col - batch_col_start - GPTQ_LAZY_BATCH_SIZE) of slice h_inv[batch_col_start:(batch_col_start+GPTQ_LAZY_BATCH_SIZE), (batch_col_start+GPTQ_LAZY_BATCH_SIZE):n_cols]
                float dot_product = 0.0;
                for (int k = 0; k < GPTQ_LAZY_BATCH_SIZE; ++k)
                {
                    float err_val = err[GPTQ_LAZY_BATCH_SIZE * target_row + k];
                    float h_inv_val = h_inv[n_cols * (batch_col_start + k) + cur_update_col];
                    dot_product += err_val * h_inv_val;
                }
                float new_weight = old_weight - dot_product;
                weight[weight_elem_idx] = new_weight;
            }
        }
        __syncthreads();
    }
}

void gptq_quant_4bit_cuda_v0(float* weight, float* scales,
                         float* zeros, const float* h_inv, float* err, uint8_t* qweight, int* counter,
                         int64_t n_rows, int64_t n_cols, bool enable_groups, bool symmetric)
{
    //const at::cuda::OptionalCUDAGuard guard(at::device_of(weight));
    if (n_rows == 0 || n_cols == 0) return;
    dim3 block_dim(GPTQ_BLOCK_SIZE, 1, 1);
    dim3 grid_dim(n_rows, 1, 1); // one block per row, each block handles all columns in batches of GPTQ_LAZY_BATCH_SIZE
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (enable_groups)
        gptq_quant_4bit_kernel_v0<true><<<grid_dim, block_dim, 0, stream>>>(weight, scales, zeros, h_inv, err, qweight, counter,
                                                                            n_rows, n_cols, symmetric);
    else
        gptq_quant_4bit_kernel_v0<false><<<grid_dim, block_dim, 0, stream>>>(weight, scales, zeros, h_inv, err, qweight, counter,
                                                                             n_rows, n_cols, symmetric);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// v1 kernel improvements over v0:
//    - 2d blocks: every block may handle multiple rows
//    - use shared memory for input weights, scales, zeros, and h_inv (for the current batch)
//    - use shared memory for the error vector (for the current batch) instead of global memory

// 2d block: blockDim.x = GPTQ_LAZY_BATCH_SIZE threads per row (one batch column per thread, like v0),
//           blockDim.y = GPTQ_V1_ROWS_PER_BLOCK rows per block.
// 8 rows -> 1024 threads per block. Step 3 reuses every h_inv load for all 8 rows (register tiling).
#define GPTQ_V1_ROWS_PER_BLOCK 8
#define GPTQ_V1_BLOCK_THREAD_COUNT (GPTQ_LAZY_BATCH_SIZE * GPTQ_V1_ROWS_PER_BLOCK)

static_assert(GPTQ_LAZY_BATCH_SIZE % WARP_SIZE == 0, "a warp must not span two rows of the block");

// h_inv of the current batch: the GPTQ_LAZY_BATCH_SIZE x GPTQ_LAZY_BATCH_SIZE diagonal block (Hinv1 in gptq_core)
// is upper triangular, so only its upper triangle is kept in shared memory, packed row by row:
// 128 * 129 / 2 floats = 33 KB instead of 64 KB (fits the 48 KB static limit, 2 blocks per SM)
#define GPTQ_V1_BATCH_H_INV_SIZE (GPTQ_LAZY_BATCH_SIZE * (GPTQ_LAZY_BATCH_SIZE + 1) / 2)

// index of element (row, col), col >= row, in the packed upper triangle of the batch h_inv block
__device__ __forceinline__ int batch_h_inv_idx(int row, int col)
{
    // rows before `row` hold GPTQ_LAZY_BATCH_SIZE, GPTQ_LAZY_BATCH_SIZE - 1, ... elements
    return row * GPTQ_LAZY_BATCH_SIZE - row * (row - 1) / 2 + (col - row);
}

// min and max over one row of the 2d block (blockDim.x = GPTQ_LAZY_BATCH_SIZE threads), result valid at threadIdx.x == 0
// must be called by all threads of the block (contains __syncthreads)
__device__ __forceinline__ void block_row_reduce_min_max(float& min_val, float& max_val)
{
    constexpr int warp_count_per_row = GPTQ_LAZY_BATCH_SIZE / WARP_SIZE;
    __shared__ float warp_min[GPTQ_V1_ROWS_PER_BLOCK][warp_count_per_row];
    __shared__ float warp_max[GPTQ_V1_ROWS_PER_BLOCK][warp_count_per_row];
    // blockDim.x is a multiple of WARP_SIZE, so each warp lies inside one row
    int lane = threadIdx.x % WARP_SIZE;
    int warp_id = threadIdx.x / WARP_SIZE;
    // step 1: reduce inside each warp
    warp_reduce_min_max(min_val, max_val);
    if (lane == 0)
    {
        warp_min[threadIdx.y][warp_id] = min_val;
        warp_max[threadIdx.y][warp_id] = max_val;
    }
    __syncthreads();
    // step 2: the first warp of each row reduces the per-warp results of that row
    if (warp_id == 0)
    {
        // 0 is a neutral padding value here because the quantization range always includes 0
        min_val = lane < warp_count_per_row ? warp_min[threadIdx.y][lane] : 0.0f;
        max_val = lane < warp_count_per_row ? warp_max[threadIdx.y][lane] : 0.0f;
        warp_reduce_min_max(min_val, max_val);
    }
}

// enable_groups = false: scales and zeros are inputs, [n_rows] (one grid per row, from Quantizer.find_params)
// enable_groups = true: scales and zeros are outputs, [n_rows, gptq_batch_phase_count] (one grid per 128 columns),
//                       fitted at the start of each batch like gptq_core.Quantizer.find_params
// symmetric: only used by the group grid fitting (enable_groups = true). Without groups, symmetric grids
//            come from Quantizer(bits, sym=True) in Python and need nothing special in the kernel.
// __launch_bounds__: required for 1024-thread blocks, it keeps the compiler at <= 64 registers per thread
// (65536 registers per SM), otherwise the launch can fail with "too many resources requested"
template <bool enable_groups>
__global__ void __launch_bounds__(GPTQ_V1_BLOCK_THREAD_COUNT) gptq_quant_4bit_kernel_v1(float* weight, float* scales,
                                          float* zeros, const float* h_inv, uint8_t* qweight, int* counter,
                                          int64_t n_rows, int64_t n_cols, bool symmetric/*, int64_t n_cols_per_group*/)
{
    // current batch of this block's rows, in shared memory
    __shared__ float batch_weight[GPTQ_V1_ROWS_PER_BLOCK][GPTQ_LAZY_BATCH_SIZE]; // W1 in gptq_core
    __shared__ float batch_err[GPTQ_V1_ROWS_PER_BLOCK][GPTQ_LAZY_BATCH_SIZE];    // Err1 in gptq_core
    __shared__ float batch_h_inv[GPTQ_V1_BATCH_H_INV_SIZE];                      // Hinv1 in gptq_core, upper triangle
    __shared__ float row_scale[GPTQ_V1_ROWS_PER_BLOCK];                          // grid of the current batch
    __shared__ float row_zero[GPTQ_V1_ROWS_PER_BLOCK];

    int gptq_batch_phase_count = (n_cols + GPTQ_LAZY_BATCH_SIZE - 1) / GPTQ_LAZY_BATCH_SIZE;
    int target_row = blockIdx.x * blockDim.y + threadIdx.y;
    int block_thread_idx = blockDim.x * threadIdx.y + threadIdx.x;
    int block_thread_count = blockDim.x * blockDim.y;
    if constexpr (!enable_groups)
    {
        // one grid per row for all columns: load it once (made visible by the __syncthreads after the batch load)
        if (threadIdx.x == 0 && target_row < n_rows)
        {
            row_scale[threadIdx.y] = scales[target_row];
            row_zero[threadIdx.y] = zeros[target_row];
        }
    }
    for (int batch_phase = 0; batch_phase < gptq_batch_phase_count; batch_phase++)
    {
        int batch_col_start = batch_phase * GPTQ_LAZY_BATCH_SIZE;
        // load the batch weights, one batch column per thread. The weights already include the lazy updates of
        // all previous batches (Step 3). Columns past n_cols and rows past n_rows are 0.
        int cur_load_col = batch_col_start + threadIdx.x;
        batch_weight[threadIdx.y][threadIdx.x] =
            cur_load_col < n_cols && target_row < n_rows ? weight[n_cols * target_row + cur_load_col] : 0.0f;
        // load the upper triangle of h_inv[batch_col_start:+128, batch_col_start:+128], shared by all rows of the block
        // (consecutive threads read consecutive columns; threads that land in the lower triangle skip)
        for (int h_inv_elem = block_thread_idx; h_inv_elem < GPTQ_LAZY_BATCH_SIZE * GPTQ_LAZY_BATCH_SIZE; h_inv_elem += block_thread_count)
        {
            int h_inv_row = h_inv_elem / GPTQ_LAZY_BATCH_SIZE;
            int h_inv_col = h_inv_elem % GPTQ_LAZY_BATCH_SIZE;
            if (h_inv_col >= h_inv_row)
            {
                bool in_range = batch_col_start + h_inv_col < n_cols; // h_inv_row <= h_inv_col, so the row is in range too
                batch_h_inv[batch_h_inv_idx(h_inv_row, h_inv_col)] =
                    in_range ? h_inv[n_cols * (batch_col_start + h_inv_row) + batch_col_start + h_inv_col] : 0.0f;
            }
        }
        __syncthreads();
        // index of the quantization grid used by this batch
        int grid_idx = enable_groups ? gptq_batch_phase_count * target_row + batch_phase : target_row;
        if constexpr (enable_groups)
        {
            // Step 0: fit the quantization grid of the current group (= batch), one batch column per thread.
            // Padding columns/rows are 0 in batch_weight, which doesn't change the range (it always includes 0).
            // Rows past n_rows still have to take part in the reduction (__syncthreads).
            float batch_min = batch_weight[threadIdx.y][threadIdx.x];
            float batch_max = batch_min;
            block_row_reduce_min_max(batch_min, batch_max);
            if (threadIdx.x == 0 && target_row < n_rows)
            {
                // same as gptq_core.Quantizer.find_params
                float x_min = fminf(batch_min, 0.0f);
                float x_max = fmaxf(batch_max, 0.0f);
                if (symmetric)
                {
                    // range symmetric around 0
                    x_max = fmaxf(fabsf(x_min), x_max);
                    if (x_min < 0.0f)
                        x_min = -x_max;
                }
                if (x_min == 0.0f && x_max == 0.0f)
                {
                    x_min = -1.0f;
                    x_max = 1.0f;
                }
                // PyTorch computes tensor / scalar as tensor * (1 / scalar), so do the same to get bit-identical
                // scales (matters for symmetric grids: the extreme weight lands exactly on the -7.5 rounding tie)
                float scale = __fmul_rn(x_max - x_min, 1.0f / MAXQ_4BIT);
                // symmetric: zero point fixed at the middle code, (maxq + 1) / 2
                float zero = symmetric ? (MAXQ_4BIT + 1.0f) / 2.0f : rintf(__fdiv_rn(-x_min, scale));
                // only this thread uses them (Step 1), so no sync is needed before reading them back
                row_scale[threadIdx.y] = scale;
                row_zero[threadIdx.y] = zero;
                scales[grid_idx] = scale;
                zeros[grid_idx] = zero;
            }
        }
        for (int i = 0; i < GPTQ_LAZY_BATCH_SIZE; ++i)
        {
            int cur_q_col = batch_col_start + i;
            if (cur_q_col < n_cols)
            {
                // Step 1: quantize a single column (each row of the block only uses 1 thread)
                if (threadIdx.x == 0 && target_row < n_rows)
                {
                    int q_elem_idx = n_cols * target_row + cur_q_col;
                    float unquantized = batch_weight[threadIdx.y][i];
                    // quantize column
                    float scale = row_scale[threadIdx.y];
                    float zero = row_zero[threadIdx.y];
                    float quantized = clamp(rintf(__fdiv_rn(unquantized, scale)) + zero, 0.0f, MAXQ_4BIT);
                    qweight[q_elem_idx] = static_cast<uint8_t>(quantized);
                    // quantization error
                    float dequantized = (quantized - zero) * scale;
                    batch_err[threadIdx.y][i] = (unquantized - dequantized) / batch_h_inv[batch_h_inv_idx(i, i)];
                }
            }
            __syncthreads();
            if (cur_q_col < n_cols)
            {
                // Step 2: each row of the block uses its GPTQ_LAZY_BATCH_SIZE threads to update weights in columns [cur_q_col, batch_col_start+GPTQ_LAZY_BATCH_SIZE-1]
                int cur_update_col = batch_col_start + threadIdx.x;
                if (cur_update_col >= cur_q_col && cur_update_col < n_cols && threadIdx.x < GPTQ_LAZY_BATCH_SIZE &&
                    target_row < n_rows)
                {
                    float old_weight = batch_weight[threadIdx.y][threadIdx.x];
                    float err_val = batch_err[threadIdx.y][i];
                    float h_inv_val = batch_h_inv[batch_h_inv_idx(i, threadIdx.x)];
                    float new_weight = old_weight - err_val * h_inv_val;
                    batch_weight[threadIdx.y][threadIdx.x] = new_weight;
                }

                // This got slower than the upper version, leaving it here for reference.
                // Step 2: update rest columns of the current batch using all threads in the block
                // a thread is assigned to cells spaced by block_thread_count in the rest of the batch, so that all threads
                // in a 1024 block are used for 1024 sequential cells of the right slice view of the batch
                /*int batch_rest_cols = GPTQ_LAZY_BATCH_SIZE - i - 1;
                int rest_values_to_update = batch_rest_cols * GPTQ_V1_ROWS_PER_BLOCK;
                for (int idx_in_rest_slice = block_thread_idx; idx_in_rest_slice < rest_values_to_update; idx_in_rest_slice += block_thread_count)
                {
                    int cur_update_row = idx_in_rest_slice / batch_rest_cols;
                    int cur_update_col_in_batch = i + 1 + idx_in_rest_slice % batch_rest_cols;
                    batch_weight[cur_update_row][cur_update_col_in_batch] -= batch_err[cur_update_row][i] *
                        batch_h_inv[batch_h_inv_idx(i, cur_update_col_in_batch)];
                }*/
            }
            __syncthreads();
        }
        // Step 3: update all remaining weights (columns to the right of the current batch), in global memory.
        // The batch weights in shared memory are not written back: they are quantized already, nothing reads them again.
        // Register tiling: the whole block works on columns (flat thread index), and each thread updates its column
        // for all GPTQ_V1_ROWS_PER_BLOCK rows of the block, so every h_inv load is reused for all rows.
        int block_row_start = blockIdx.x * blockDim.y;
        int block_row_count = min(static_cast<int64_t>(GPTQ_V1_ROWS_PER_BLOCK), n_rows - block_row_start); // last block may be partial
        for (int cur_update_col = batch_col_start + GPTQ_LAZY_BATCH_SIZE + block_thread_idx; cur_update_col < n_cols; cur_update_col += block_thread_count)
        {
            // need to mult(dot product) row (block_row_start + row) of err and
            // col (cur_update_col - batch_col_start - GPTQ_LAZY_BATCH_SIZE) of slice h_inv[batch_col_start:(batch_col_start+GPTQ_LAZY_BATCH_SIZE), (batch_col_start+GPTQ_LAZY_BATCH_SIZE):n_cols]
            float dot_product[GPTQ_V1_ROWS_PER_BLOCK] = {}; // one accumulator per row, in registers
            for (int k = 0; k < GPTQ_LAZY_BATCH_SIZE; ++k)
            {
                float h_inv_val = h_inv[n_cols * (batch_col_start + k) + cur_update_col]; // loaded once, coalesced
#pragma unroll
                for (int row = 0; row < GPTQ_V1_ROWS_PER_BLOCK; ++row)
                {
                    float err_val = batch_err[row][k]; // same address for all threads -> broadcast
                    dot_product[row] += err_val * h_inv_val;
                }
            }
            for (int row = 0; row < block_row_count; ++row)
            {
                int weight_elem_idx = n_cols * (block_row_start + row) + cur_update_col;
                float old_weight = weight[weight_elem_idx];
                float new_weight = old_weight - dot_product[row];
                weight[weight_elem_idx] = new_weight;
            }
        }
        __syncthreads(); // batch_weight, batch_err and batch_h_inv are overwritten by the next batch
    }
}

void gptq_quant_4bit_cuda_v1(float* weight, float* scales,
                         float* zeros, const float* h_inv, uint8_t* qweight, int* counter,
                         int64_t n_rows, int64_t n_cols, bool enable_groups, bool symmetric)
{
    if (n_rows == 0 || n_cols == 0) return;
    dim3 block_dim(GPTQ_LAZY_BATCH_SIZE, GPTQ_V1_ROWS_PER_BLOCK, 1);
    dim3 grid_dim((n_rows + GPTQ_V1_ROWS_PER_BLOCK - 1) / GPTQ_V1_ROWS_PER_BLOCK, 1, 1); // GPTQ_V1_ROWS_PER_BLOCK rows per block
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (enable_groups)
        gptq_quant_4bit_kernel_v1<true><<<grid_dim, block_dim, 0, stream>>>(weight, scales, zeros, h_inv, qweight, counter,
                                                                            n_rows, n_cols, symmetric);
    else
        gptq_quant_4bit_kernel_v1<false><<<grid_dim, block_dim, 0, stream>>>(weight, scales, zeros, h_inv, qweight, counter,
                                                                             n_rows, n_cols, symmetric);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
