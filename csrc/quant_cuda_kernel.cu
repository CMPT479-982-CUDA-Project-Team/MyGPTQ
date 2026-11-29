// CUDA kernels for quant_cuda. Bindings are in quant_cuda.cpp.
// Include ATen (not torch/extension.h) in .cu files: keeps Python/pybind headers out of nvcc.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <cstdint>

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
// 4 rows -> 512 threads per block, so 3 blocks fit on one SM (1536 threads max on sm_120)
#define GPTQ_V1_ROWS_PER_BLOCK 4

static_assert(GPTQ_LAZY_BATCH_SIZE % WARP_SIZE == 0, "a warp must not span two rows of the block");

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
template <bool enable_groups>
__global__ void gptq_quant_4bit_kernel_v1(float* weight, float* scales,
                                          float* zeros, const float* h_inv, float* err, uint8_t* qweight, int* counter,
                                          int64_t n_rows, int64_t n_cols, bool symmetric/*, int64_t n_cols_per_group*/)
{
    int gptq_batch_phase_count = (n_cols + GPTQ_LAZY_BATCH_SIZE - 1) / GPTQ_LAZY_BATCH_SIZE;
    int target_row = blockIdx.x * blockDim.y + threadIdx.y;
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
            // columns past n_cols (last partial group) and rows past n_rows use 0, which doesn't change the range
            // (it always includes 0). Rows past n_rows still have to take part in the reduction (__syncthreads).
            float batch_min = cur_fit_col < n_cols && target_row < n_rows ? weight[n_cols * target_row + cur_fit_col] : 0.0f;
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
                // Step 2: each row of the block uses its GPTQ_LAZY_BATCH_SIZE threads to update weights in columns [cur_q_col, batch_col_start+GPTQ_LAZY_BATCH_SIZE-1]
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

void gptq_quant_4bit_cuda_v1(float* weight, float* scales,
                         float* zeros, const float* h_inv, float* err, uint8_t* qweight, int* counter,
                         int64_t n_rows, int64_t n_cols, bool enable_groups, bool symmetric)
{
    if (n_rows == 0 || n_cols == 0) return;
    dim3 block_dim(GPTQ_LAZY_BATCH_SIZE, GPTQ_V1_ROWS_PER_BLOCK, 1);
    dim3 grid_dim((n_rows + GPTQ_V1_ROWS_PER_BLOCK - 1) / GPTQ_V1_ROWS_PER_BLOCK, 1, 1); // GPTQ_V1_ROWS_PER_BLOCK rows per block
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (enable_groups)
        gptq_quant_4bit_kernel_v1<true><<<grid_dim, block_dim, 0, stream>>>(weight, scales, zeros, h_inv, err, qweight, counter,
                                                                            n_rows, n_cols, symmetric);
    else
        gptq_quant_4bit_kernel_v1<false><<<grid_dim, block_dim, 0, stream>>>(weight, scales, zeros, h_inv, err, qweight, counter,
                                                                             n_rows, n_cols, symmetric);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
