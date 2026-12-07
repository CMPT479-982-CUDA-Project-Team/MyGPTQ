// Python bindings for the custom CUDA kernels (module name: quant_cuda).
// Each op: a host wrapper here checks inputs, then calls the launcher in a .cu file.
#include <torch/extension.h>

// ---- launchers (defined in quant_cuda_kernel.cu) ----
void unpack_4bit_cuda(const torch::Tensor& packed, torch::Tensor& out);
void dequant_4bit_half_cuda(const torch::Tensor& packed, const torch::Tensor& scales, const torch::Tensor& zeros,
                            const torch::Tensor& g_idx, torch::Tensor& out);
void gptq_quant_4bit_cuda_v0(float* weight, float* scales,
                             float* zeros, const float* h_inv, float* err, uint8_t* qweight, int* counter,
                             int64_t n_rows, int64_t n_cols, bool enable_groups, bool symmetric);
void gptq_quant_4bit_cuda_v1(float* weight, float* scales,
                             float* zeros, const float* h_inv, uint8_t* qweight, int* counter,
                             int64_t n_rows, int64_t n_cols, bool enable_groups, bool symmetric);


// ---- 3-bit qmv launchers (defined in qmv_kernel.cu) ----

// 1 thread responsible for column of mat
void qmv_v0(torch::Tensor vec, torch::Tensor mat, torch::Tensor mul, torch::Tensor scales, torch::Tensor zeros,
            int threads);
void qmv_v1(torch::Tensor vec, torch::Tensor mat, torch::Tensor mul, torch::Tensor scales, torch::Tensor zeros,
            int threads, int k_per_block);
void qmv_v2(torch::Tensor vec, torch::Tensor mat, torch::Tensor out, torch::Tensor scales, torch::Tensor zeros,
            torch::Tensor bias, torch::Tensor workspace, torch::Tensor counter, int threads, int k_per_block);
void qmv_v2_orig(torch::Tensor vec, torch::Tensor mat, torch::Tensor out, torch::Tensor scales, torch::Tensor zeros,
                 torch::Tensor bias, torch::Tensor workspace, torch::Tensor counter, int threads, int k_per_block,
                 bool relu, bool residual);

// ---- 4-bit qmv launchers (defined in qmv4_kernel.cu) ----
// mat: (N, K/8) int32, the repo's saved 4-bit format viewed as int32
// in a nutshell: 8 weights are packed into one word
void qmv4_v2(torch::Tensor vec, torch::Tensor mat, torch::Tensor out, torch::Tensor scales, torch::Tensor zeros,
             torch::Tensor bias, torch::Tensor workspace, torch::Tensor counter, int threads, int k_per_block);
void qmv4_v2_orig(torch::Tensor vec, torch::Tensor mat, torch::Tensor out, torch::Tensor scales, torch::Tensor zeros,
                  torch::Tensor bias, torch::Tensor workspace, torch::Tensor counter, int threads, int k_per_block,
                  bool relu, bool residual);

// all GPTQ kernel versions share the launcher signature of v1 (v0 through the adapter below)
using gptq_quant_4bit_launcher = decltype(&gptq_quant_4bit_cuda_v1);

// must match GPTQ_LAZY_BATCH_SIZE in quant_cuda_kernel.cu (columns per lazy batch = per group)
#define GPTQ_LAZY_BATCH_SIZE 128

// v0 keeps the scaled quantization errors of the current lazy batch in a global buffer,
// [n_rows, GPTQ_LAZY_BATCH_SIZE]; later versions keep them in shared memory. Allocated on the current device,
// which is where the kernel runs (the caching allocator keeps it valid until the kernel is done on this stream).
static void gptq_quant_4bit_cuda_v0_with_err_buffer(float* weight, float* scales,
                                                    float* zeros, const float* h_inv, uint8_t* qweight, int* counter,
                                                    int64_t n_rows, int64_t n_cols, bool enable_groups, bool symmetric) {
  auto err = torch::zeros({n_rows, GPTQ_LAZY_BATCH_SIZE}, torch::dtype(torch::kFloat32).device(torch::kCUDA));
  gptq_quant_4bit_cuda_v0(weight, scales, zeros, h_inv, err.data_ptr<float>(), qweight, counter,
                          n_rows, n_cols, enable_groups, symmetric);
}

#define CHECK_CUDA(x) TORCH_CHECK((x).is_cuda(), #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK((x).is_contiguous(), #x " must be contiguous")
#define CHECK_INPUT(x) \
  CHECK_CUDA(x);       \
  CHECK_CONTIGUOUS(x)

// Unpack [rows, cols/2] uint8 (high nibble = even column, low nibble = odd column, as in
// quant_common.pack_4bit_quantized_weight) into [rows, cols] uint8 codes.
// Also serves as the smoke test for the build toolchain.
torch::Tensor unpack_4bit(const torch::Tensor& packed) {
  CHECK_INPUT(packed);
  TORCH_CHECK(packed.scalar_type() == torch::kUInt8, "packed must be uint8");
  TORCH_CHECK(packed.dim() == 2, "packed must be 2-D [rows, cols/2]");
  auto out = torch::empty({packed.size(0), packed.size(1) * 2}, packed.options());
  unpack_4bit_cuda(packed, out);
  return out;
}

// Dequantize packed 4-bit weights straight to fp16: [rows, cols/2] uint8 (format of unpack_4bit) with
// scales/zeros [rows, n_groups] float32 and g_idx [cols] int64 -> [rows, cols] half.
// Same values as QuantizedWeight.dequantize().to(torch.half).
torch::Tensor dequant_4bit_half(const torch::Tensor& packed, const torch::Tensor& scales, const torch::Tensor& zeros,
                                const torch::Tensor& g_idx) {
  CHECK_INPUT(packed);
  CHECK_INPUT(scales);
  CHECK_INPUT(zeros);
  CHECK_INPUT(g_idx);
  TORCH_CHECK(packed.scalar_type() == torch::kUInt8, "packed must be uint8");
  TORCH_CHECK(scales.scalar_type() == torch::kFloat32, "scales must be float32");
  TORCH_CHECK(zeros.scalar_type() == torch::kFloat32, "zeros must be float32");
  TORCH_CHECK(g_idx.scalar_type() == torch::kInt64, "g_idx must be int64");
  TORCH_CHECK(packed.dim() == 2, "packed must be 2-D [rows, cols/2]");
  auto out = torch::empty({packed.size(0), packed.size(1) * 2}, packed.options().dtype(torch::kHalf));
  dequant_4bit_half_cuda(packed, scales, zeros, g_idx, out);
  return out;
}

// GPTQ (no groups, no act-order) on one weight matrix with the given kernel version. Returns uint8 codes [rows, cols].
// weight: [rows, cols] fp32 (not modified; the kernel works on a copy)
// scales, zeros: [rows] or [rows, 1] fp32 per-row grid (from gptq_core.Quantizer.find_params)
// h_inv: [cols, cols] fp32, upper Cholesky factor of H^-1 (Hinv in gptq_core.GPTQ.quantize)
static torch::Tensor gptq_quant_4bit(gptq_quant_4bit_launcher launcher, const torch::Tensor& weight,
                                     const torch::Tensor& scales, const torch::Tensor& zeros, const torch::Tensor& h_inv) {
  CHECK_INPUT(weight);
  CHECK_INPUT(scales);
  CHECK_INPUT(zeros);
  CHECK_INPUT(h_inv);

  TORCH_CHECK(weight.scalar_type() == torch::kFloat32, "weight must be float32");
  TORCH_CHECK(scales.scalar_type() == torch::kFloat32, "scales must be float32");
  TORCH_CHECK(zeros.scalar_type() == torch::kFloat32, "zeros must be float32");
  TORCH_CHECK(h_inv.scalar_type() == torch::kFloat32, "h_inv must be float32");

  const int64_t n_rows = weight.size(0), n_cols = weight.size(1);
  auto weight_copy = weight.clone();  // the kernel updates the weights in place (error compensation)
  auto qweight = torch::empty({n_rows, n_cols}, weight.options().dtype(torch::kUInt8));

  // scales/zeros are read-only inputs in this mode
  launcher(weight_copy.data_ptr<float>(), const_cast<float*>(scales.data_ptr<float>()),
                          const_cast<float*>(zeros.data_ptr<float>()), h_inv.data_ptr<float>(),
                          qweight.data_ptr<uint8_t>(), nullptr /* counter: not used by the kernel anymore */,
                          n_rows, n_cols, false, false /* symmetric: already in the given scales/zeros */);
  return qweight;
}

// GPTQ with groups of GPTQ_LAZY_BATCH_SIZE (128) columns, no act-order (permute W/H in Python for that).
// The kernel fits each group's grid itself, at the start of the group, on the error-compensated weights.
// Returns (qweight [rows, cols] uint8, scales [rows, n_groups] fp32, zeros [rows, n_groups] fp32).
// weight, h_inv: same as gptq_quant_4bit; sym: symmetric grids (zero point fixed at 8)
static std::vector<torch::Tensor> gptq_quant_4bit_groups(gptq_quant_4bit_launcher launcher, const torch::Tensor& weight,
                                                         const torch::Tensor& h_inv, bool sym) {
  CHECK_INPUT(weight);
  CHECK_INPUT(h_inv);

  TORCH_CHECK(weight.scalar_type() == torch::kFloat32, "weight must be float32");
  TORCH_CHECK(h_inv.scalar_type() == torch::kFloat32, "h_inv must be float32");

  const int64_t n_rows = weight.size(0), n_cols = weight.size(1);
  const int64_t n_groups = (n_cols + GPTQ_LAZY_BATCH_SIZE - 1) / GPTQ_LAZY_BATCH_SIZE;
  auto weight_copy = weight.clone();  // the kernel updates the weights in place (error compensation)
  auto qweight = torch::empty({n_rows, n_cols}, weight.options().dtype(torch::kUInt8));
  auto scales = torch::empty({n_rows, n_groups}, weight.options());
  auto zeros = torch::empty({n_rows, n_groups}, weight.options());

  launcher(weight_copy.data_ptr<float>(), scales.data_ptr<float>(), zeros.data_ptr<float>(),
                          h_inv.data_ptr<float>(), qweight.data_ptr<uint8_t>(),
                          nullptr /* counter: not used by the kernel anymore */, n_rows, n_cols, true, sym);
  return {qweight, scales, zeros};
}

// ---- one pair of entry points per kernel version ----
torch::Tensor gptq_quant_4bit_v0(const torch::Tensor& weight, const torch::Tensor& scales,
                                 const torch::Tensor& zeros, const torch::Tensor& h_inv) {
  return gptq_quant_4bit(gptq_quant_4bit_cuda_v0_with_err_buffer, weight, scales, zeros, h_inv);
}
std::vector<torch::Tensor> gptq_quant_4bit_v0_groups(const torch::Tensor& weight, const torch::Tensor& h_inv, bool sym) {
  return gptq_quant_4bit_groups(gptq_quant_4bit_cuda_v0_with_err_buffer, weight, h_inv, sym);
}
torch::Tensor gptq_quant_4bit_v1(const torch::Tensor& weight, const torch::Tensor& scales,
                                 const torch::Tensor& zeros, const torch::Tensor& h_inv) {
  return gptq_quant_4bit(gptq_quant_4bit_cuda_v1, weight, scales, zeros, h_inv);
}
std::vector<torch::Tensor> gptq_quant_4bit_v1_groups(const torch::Tensor& weight, const torch::Tensor& h_inv, bool sym) {
  return gptq_quant_4bit_groups(gptq_quant_4bit_cuda_v1, weight, h_inv, sym);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("unpack_4bit", &unpack_4bit, "Unpack 4-bit codes [rows, cols/2] -> [rows, cols] (uint8, CUDA)");
  m.def("dequant_4bit_half", &dequant_4bit_half,
        "Dequantize packed 4-bit weights [rows, cols/2] -> [rows, cols] (half, CUDA)");
  m.def("gptq_quant_4bit_v0", &gptq_quant_4bit_v0, "GPTQ quantization (v0) (float32, CUDA)");
  m.def("gptq_quant_4bit_v0_groups", &gptq_quant_4bit_v0_groups,
        "GPTQ quantization (v0) with groups of 128 columns -> (qweight, scales, zeros) (float32, CUDA)",
        py::arg("weight"), py::arg("h_inv"), py::arg("sym") = false);
  m.def("gptq_quant_4bit_v1", &gptq_quant_4bit_v1, "GPTQ quantization (v1: 2d blocks) (float32, CUDA)");
  m.def("gptq_quant_4bit_v1_groups", &gptq_quant_4bit_v1_groups,
        "GPTQ quantization (v1: 2d blocks) with groups of 128 columns -> (qweight, scales, zeros) (float32, CUDA)",
        py::arg("weight"), py::arg("h_inv"), py::arg("sym") = false);

  // 3-bit qmv
    m.def("qmv_v0", &qmv_v0,
        py::arg("vec"), py::arg("mat"), py::arg("mul"), py::arg("scales"), py::arg("zeros"), py::arg("threads") = 256);
  m.def("qmv_v1", &qmv_v1,
        py::arg("vec"), py::arg("mat"), py::arg("mul"), py::arg("scales"), py::arg("zeros"),
        py::arg("threads") = 256, py::arg("k_per_block") = 512);
  m.def("qmv_v2", &qmv_v2,
        py::arg("vec"), py::arg("mat"), py::arg("out"), py::arg("scales"), py::arg("zeros"), py::arg("bias"),
        py::arg("workspace"), py::arg("counter"), py::arg("threads") = 128, py::arg("k_per_block") = 256);
  m.def("qmv_v2_orig", &qmv_v2_orig, py::arg("vec"), py::arg("mat"), py::arg("out"), py::arg("scales"), py::arg("zeros"),
        py::arg("bias"), py::arg("workspace"), py::arg("counter"), py::arg("threads") = 256, py::arg("k_per_block") = 512,
        py::arg("relu") = false, py::arg("residual") = false);

  // 4-bit qmv
  m.def("qmv4_v2", &qmv4_v2,
        py::arg("vec"), py::arg("mat"), py::arg("out"), py::arg("scales"), py::arg("zeros"), py::arg("bias"),
        py::arg("workspace"), py::arg("counter"), py::arg("threads") = 128, py::arg("k_per_block") = 256);
  m.def("qmv4_v2_orig", &qmv4_v2_orig, py::arg("vec"), py::arg("mat"), py::arg("out"), py::arg("scales"), py::arg("zeros"),
        py::arg("bias"), py::arg("workspace"), py::arg("counter"), py::arg("threads") = 512, py::arg("k_per_block") = 1024,
        py::arg("relu") = false, py::arg("residual") = false);
}
