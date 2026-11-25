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
// does not consider groups for now
// always use 1d block size 1024
// TODO: consider symmetric quantization
#define GPTQ_BLOCK_SIZE 1024
#define GPTQ_LAZY_BATCH_SIZE 128
#define MAXQ_4BIT 15.0

__device__ cuda::atomic<int, cuda::thread_scope_device> quant_block_counter{0};
__device__ cuda::atomic<int, cuda::thread_scope_device> in_batch_update_block_counter{0};
__device__ cuda::atomic<int, cuda::thread_scope_device> global_update_block_counter{0};

__global__ void gptq_quant_4bit_kernel_v0(float* weight, const float* scales,
                                          const float* zeros, const float* h_inv, float* err, uint8_t* qweight, int* counter,
                                          int64_t n_rows, int64_t n_cols/*, int64_t n_cols_per_group*/)
{
    int gptq_batch_phase_count = (n_rows + GPTQ_LAZY_BATCH_SIZE - 1) / GPTQ_LAZY_BATCH_SIZE;
    int blocks_per_q_col = (n_rows + GPTQ_BLOCK_SIZE - 1) / GPTQ_BLOCK_SIZE;
    int in_batch_update_rows_per_block = GPTQ_BLOCK_SIZE / GPTQ_LAZY_BATCH_SIZE;
    int blocks_per_in_batch_update = (n_rows + in_batch_update_rows_per_block - 1) / in_batch_update_rows_per_block;
    for (int batch_phase = 0; batch_phase < gptq_batch_phase_count; batch_phase++)
    {
        int batch_col_start = batch_phase * GPTQ_LAZY_BATCH_SIZE;
        for (int i = 0; i < GPTQ_LAZY_BATCH_SIZE; ++i)
        {
            int cur_q_col = batch_col_start + i;
            if (cur_q_col < n_cols)
            {
                // Step 1: use all threads to quantize a single column (1024 row per block)
                int cur_q_row = blockIdx.x * GPTQ_BLOCK_SIZE + threadIdx.x;
                if (cur_q_row < n_rows)
                {
                    int q_elem_idx = n_cols * cur_q_row + cur_q_col;
                    float unquantized = weight[q_elem_idx];
                    // quantize column
                    float quantized = clamp(unquantized / scales[cur_q_row] + zeros[cur_q_row], 0.0, MAXQ_4BIT);
                    qweight[q_elem_idx] = static_cast<uint8_t>(quantized);
                    // quantization error
                    int err_idx = GPTQ_LAZY_BATCH_SIZE * cur_q_row + i;
                    err[err_idx] = (quantized - unquantized) / h_inv[n_cols * cur_q_row + cur_q_col];
                    // block-level sync
                    __syncthreads();
                    // global sync using atomic variable, only proceed to the next part when quant_block_counter reaches blocks_per_q_col
                    if (threadIdx.x == 0)
                    {
                        quant_block_counter.fetch_add(1, cuda::memory_order_relaxed); // TODO: what memory order to use here?
                    }
                    // TODO: finish sync code
                }
                while (quant_block_counter.load(cuda::memory_order_relaxed) < blocks_per_q_col) {/* busy wait for all blocks */ }
                // Step 2: use 8x128 blocks to updates weights in columns [cur_q_col, batch_col_start+GPTQ_LAZY_BATCH_SIZE-1], for all rows
                int2 update_block_dim = make_int2(GPTQ_BLOCK_SIZE / GPTQ_LAZY_BATCH_SIZE, GPTQ_LAZY_BATCH_SIZE);
                int2 thread_idx_2d = make_int2(threadIdx.x % GPTQ_LAZY_BATCH_SIZE, threadIdx.x / GPTQ_LAZY_BATCH_SIZE);
                int cur_update_col = batch_col_start + thread_idx_2d.x;
                int cur_update_row = blockIdx.x * update_block_dim.y + thread_idx_2d.y;
                if (cur_update_col >= cur_q_col && cur_update_col < n_cols &&
                    cur_update_row < n_rows)
                {
                    int weight_elem_idx = n_cols * cur_update_row + cur_update_col;
                    float old_weight = weight[weight_elem_idx];
                    float err_val = err[GPTQ_LAZY_BATCH_SIZE * cur_update_row + (cur_update_col - batch_col_start)];
                    float h_inv_val = h_inv[n_cols * cur_q_col + cur_update_col];
                    float new_weight = old_weight - err_val * h_inv_val;
                }
                if (threadIdx.x == 0)
                {
                    in_batch_update_block_counter.fetch_add(1, cuda::memory_order_relaxed); // TODO: what memory order to use here?
                }
            }
        }
        while (in_batch_update_block_counter.load(cuda::memory_order_relaxed) < blocks_per_in_batch_update) {/* busy wait for all blocks */ }
        // update all remaining weights (columns to the right of the current batch)
        // use 32x32 sized blocks, mostly matrix multiplication style
        int2 update_block_dim = make_int2(32, 32);
        int2 update_grid_dim = make_int2((n_cols + update_block_dim.x - 1) / update_block_dim.x, (n_rows + update_block_dim.y - 1) / update_block_dim.y);
        int2 thread_idx_2d = make_int2(threadIdx.x % update_block_dim.x, threadIdx.x / update_block_dim.x);
        int2 block_idx_2d = make_int2(blockIdx.x % update_grid_dim.x, blockIdx.x / update_grid_dim.x);
        int cur_update_col = block_idx_2d.x * update_block_dim.x + thread_idx_2d.x;
        int cur_update_row = block_idx_2d.y * update_block_dim.y + thread_idx_2d.y;
        // only the right side of the 2d grid will be in use
        if (cur_update_col >= batch_col_start + GPTQ_LAZY_BATCH_SIZE && cur_update_col < n_cols &&
            cur_update_row < n_rows)
        {
            int weight_elem_idx = n_cols * cur_update_row + cur_update_col;
            float old_weight = weight[weight_elem_idx];
            // need to mult(dot product) row cur_update_row of err and 
            // col (cur_update_col - batch_col_start - GPTQ_LAZY_BATCH_SIZE) of slice h_inv[batch_col_start:(batch_col_start+GPTQ_LAZY_BATCH_SIZE), (batch_col_start+GPTQ_LAZY_BATCH_SIZE):n_cols]
            float dot_product = 0.0;
            for (int k = 0; k < GPTQ_LAZY_BATCH_SIZE; ++k)
            {
                float err_val = err[GPTQ_LAZY_BATCH_SIZE * cur_update_row + k];
                float h_inv_val = h_inv[n_cols * (batch_col_start + k) + cur_update_col];
                dot_product += err_val * h_inv_val;
            }
            float new_weight = old_weight - dot_product;
            weight[weight_elem_idx] = new_weight;
        }
        if (threadIdx.x == 0)
        {
            global_update_block_counter.fetch_add(1, cuda::memory_order_relaxed); // TODO: what memory order to use here?
        }
        while (global_update_block_counter.load(cuda::memory_order_relaxed) < update_grid_dim.x * update_grid_dim.y) {/* busy wait for all blocks */ }
    }
}

void gptq_quant_4bit_cuda_v0(float* weight, const float* scales,
                         const float* zeros, const float* h_inv, float* err, uint8_t* qweight, int* counter,
                         int64_t n_rows, int64_t n_cols)
{
    const at::cuda::OptionalCUDAGuard guard(at::device_of(weight));
    if (n_rows == 0 || n_cols == 0) return;
    constexpr int threads = GPTQ_BLOCK_SIZE;
    const int64_t blocks = (n_rows + threads - 1) / threads;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    gptq_quant_4bit_kernel_v0<<<blocks, threads, 0, stream>>>(weight, scales, zeros, h_inv, err, qweight, counter,
                                                              n_rows, n_cols);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}