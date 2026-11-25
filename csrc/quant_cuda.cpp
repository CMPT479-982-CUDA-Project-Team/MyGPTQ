// Python bindings for the custom CUDA kernels (module name: quant_cuda).
// Each op: a host wrapper here checks inputs, then calls the launcher in a .cu file.
#include <torch/extension.h>

// ---- launchers (defined in quant_cuda_kernel.cu) ----
void unpack_4bit_cuda(const torch::Tensor& packed, torch::Tensor& out);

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

torch::Tensor gptq_quant_4bit_v0(const torch::Tensor& weight, const torch::Tensor& scales, const torch::Tensor& zeros, const torch::Tensor& h_inv, const torch::Tensor& err, const torch::Tensor& qweight, const torch::Tensor& counter) {
  CHECK_INPUT(weight);
  CHECK_INPUT(scales);
  CHECK_INPUT(zeros);
  CHECK_INPUT(h_inv);
  CHECK_INPUT(err);
  CHECK_INPUT(qweight);
  CHECK_INPUT(counter);

  TORCH_CHECK(weight.scalar_type() == torch::kFloat32, "weight must be float32");
  TORCH_CHECK(scales.scalar_type() == torch::kFloat32, "scales must be float32");
  TORCH_CHECK(zeros.scalar_type() == torch::kFloat32, "zeros must be float32");
  TORCH_CHECK(h_inv.scalar_type() == torch::kFloat32, "h_inv must be float32");
  TORCH_CHECK(err.scalar_type() == torch::kFloat32, "err must be float32");
  TORCH_CHECK(qweight.scalar_type() == torch::kUInt8, "qweight must be uint8");
  TORCH_CHECK(counter.scalar_type() == torch::kInt32, "counter must be int32");

  gptq_quant_4bit_kernel_v0(weight.data_ptr<float>(), scales.data_ptr<float>(), zeros.data_ptr<float>(), h_inv.data_ptr<float>(), err.data_ptr<float>(), qweight.data_ptr<uint8_t>(), counter.data_ptr<int>(), weight.size(0), weight.size(1));
  return qweight;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("unpack_4bit", &unpack_4bit, "Unpack 4-bit codes [rows, cols/2] -> [rows, cols] (uint8, CUDA)");
  m.def("gptq_quant_4bit_v0", &gptq_quant_4bit_v0, "GPTQ quantization (v0) (float32, CUDA)");
}
