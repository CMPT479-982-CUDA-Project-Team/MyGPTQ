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

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("unpack_4bit", &unpack_4bit, "Unpack 4-bit codes [rows, cols/2] -> [rows, cols] (uint8, CUDA)");
}
