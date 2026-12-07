import os, sys, time
import numpy as np
import torch
import torch.nn as nn
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))

from quant_pack import QuantLinear, load_quantized, unpack_codes
import quant_cuda
from gptq_orig_kernel import orig
from inference_testing_commons import pack3
from quant_common import QuantConfig, QuantizedLinearLayerPacked4, load_quantized_opt_model
from quant_common import unpack_4bit_quantized_weight
from opt_model_utils import OPTModelAdapter

REPO = os.path.dirname(HERE)
MODEL_DIR = os.path.join(REPO, "resources", "opt-6.7b-w3-g-1")   # simple-gptq-v1 checkpoint (not in git)
TOKENS = os.path.join(REPO, "cache", "c4_val_opt_seq2048.pt")    # tokenized C4 val, same file data_c4.get_c4_eval writes
MODEL_DIR4 = os.path.join(REPO, "output", "opt-6.7b_gptq_cuda_v1_w4_g-1")   # this repo's 4-bit run: model.pt + info.json


class OrigQ3Linear(nn.Module):
    """A linear layer that runs the original 3-bit kernel."""

    def __init__(self, ql):
        super().__init__()
        if isinstance(ql, QuantizedLinearLayerPacked4):        # this repo's checkpoint: 3-bit codes stored two per byte
            codes = unpack_4bit_quantized_weight(ql.qweight_obj).codes
        else:
            codes = unpack_codes(ql.qweight, 3, ql.in_features)   # (out, in) codes 0..7
        self.mat = pack3(codes.t().contiguous()) # (in*3/32, out): the kernel's layout
        self.scales = ql.scales.view(-1).float()
        self.zeros = ql.zeros.view(-1).float() * self.scales   # the kernel wants zero * scale
        self.bias = ql.bias.float()

    def forward(self, x):
        y = self.bias.clone()                                  # the kernel adds into y
        orig.vecquant3matmul_faster(x.reshape(-1).half(), self.mat, y, self.scales, self.zeros)
        return y.to(x.dtype).reshape(*x.shape[:-1], -1)

WORKSPACE = torch.zeros(32768, device="cuda")
COUNTER = torch.zeros(32768, dtype=torch.int32, device="cuda")


class MyQ3LinearV1(OrigQ3Linear):
    """A linear layer on my v1 kernel: same path as orig (copy bias, kernel adds into it, cast), my matvec."""

    def forward(self, x):
        y = self.bias.clone()                                              # y = bias (float), the kernel adds into it
        quant_cuda.qmv_v1(x.reshape(-1), self.mat, y, self.scales, self.zeros)   # y += x @ W, default threads / k_per_block
        return y.to(x.dtype).reshape(*x.shape[:-1], -1)                    # cast to half

class MyQ3Linear(OrigQ3Linear):
    """A linear layer on my v2 kernel: half in, half out, bias inside, one launch."""

    def __init__(self, ql):
        super().__init__(ql)                                   # same repacking as OrigQ3Linear
        self.bias = ql.bias.half()                             # v2 reads the bias as half

    def forward(self, x):
        out = torch.empty(self.mat.shape[1], device="cuda", dtype=torch.half)   # no launch, v2 overwrites it
        quant_cuda.qmv_v2(x.reshape(-1), self.mat, out, self.scales, self.zeros, self.bias, WORKSPACE, COUNTER)
        return out.view(*x.shape[:-1], -1)

class MyQ3LinearV2Orig(OrigQ3Linear):
    """A linear layer on my v2_orig kernel: half in, half out, bias inside, one launch."""

    def __init__(self, ql):
        super().__init__(ql)                                   # same repacking as OrigQ3Linear
        self.bias = ql.bias.half()                             # v2_orig reads the bias as half

    def forward(self, x, out=None, relu=False, residual=False):
        if out is None:   # with residual=True, out must already hold h: the kernel does out += x W + b
            out = torch.empty(self.mat.shape[1], device="cuda", dtype=torch.half)   # no launch, v2_orig overwrites it
        quant_cuda.qmv_v2_orig(x.reshape(-1), self.mat, out, self.scales, self.zeros, self.bias, WORKSPACE, COUNTER, relu=relu, residual=residual)
        return out.view(*x.shape[:-1], -1)

def swap_layers(model, cls):
    names = [name for name, m in model.named_modules()
             if isinstance(m, (QuantLinear, QuantizedLinearLayerPacked4))]   # 3-bit or 4-bit checkpoint
    for name in names:
        parent_name, child = name.rsplit(".", 1)
        parent = model.get_submodule(parent_name)
        m = getattr(parent, child)
        m_gpu = m.to("cuda")
        setattr(parent, child, cls(m_gpu))
        del m, m_gpu


class MyQ4Linear(nn.Module):
    """A linear layer on my 4-bit v2 kernel: half in, half out, bias inside, one launch.
    The checkpoint's packed weights, (out, in/2) uint8 viewed as (out, in/8) int32, are transposed once to (in/8, out),
    so that the threads of a warp (neighbouring outputs) read consecutive words: coalesced loads."""

    def __init__(self, ql):
        super().__init__()
        self.mat = ql.qweight.view(torch.int32).t().contiguous()   # (in/8, out): word j of every output is contiguous
        self.scales = ql.scales.float().contiguous()           # (out, 1)
        self.zeros = ql.zeros.float().contiguous()             # (out, 1), a code: w = scale * (code - zero)
        self.bias = ql.bias.half()                             # the kernel reads the bias as half

    def forward(self, x):
        out = torch.empty(self.mat.shape[1], device="cuda", dtype=torch.half)   # columns are outputs
        quant_cuda.qmv4_v2(x.reshape(-1), self.mat, out, self.scales, self.zeros, self.bias, WORKSPACE, COUNTER)
        return out.view(*x.shape[:-1], -1)

class MyQ4LinearV2Orig(MyQ4Linear):
    """A linear layer on my 4-bit v2_orig kernel: half in, half out, bias inside, one launch."""

    def __init__(self, ql):
        super().__init__(ql)
        K = self.mat.shape[0] * 8
        self.k_pb = 1024 if K % 1024 == 0 else 512   # the grid has K / k_pb slices, so k_pb must divide K (2.7B: 2560)

    def forward(self, x, out=None, relu=False, residual=False):
        if out is None:   # with residual=True, out must already hold h: the kernel does out += x W + b
            out = torch.empty(self.mat.shape[1], device="cuda", dtype=torch.half)   # no launch, v2_orig overwrites it
        quant_cuda.qmv4_v2_orig(x.reshape(-1), self.mat, out, self.scales, self.zeros, self.bias, WORKSPACE, COUNTER, relu=relu, residual=residual, k_per_block=self.k_pb)
        return out.view(*x.shape[:-1], -1)

@torch.no_grad()
def decode(model, ids):
    """Feed the tokens one at a time, like generation. Returns per-token times and losses."""
    past, times, nll = None, [], []
    for i in range(ids.shape[1]):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model(ids[:, i : i + 1], past_key_values=past, use_cache=True)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
        past = out.past_key_values
        if i + 1 < ids.shape[1]:   # how well did it predict the real next token?
            nll.append(nn.functional.cross_entropy(out.logits[0, -1].float(), ids[0, i + 1]).item())
    return times, nll


def main():
    LAYERS = {"orig": OrigQ3Linear,
            "adjLinear": MyQ3Linear,
            "adjLinearV1": MyQ3LinearV1,
            "adjLinearV2Orig": MyQ3LinearV2Orig,
            "adjLinear4": MyQ4Linear,               # 4-bit, use with --bits 4
            "adjLinearV2Orig4": MyQ4LinearV2Orig}   # 4-bit, use with --bits 4
    parser = argparse.ArgumentParser()
    parser.add_argument("--layer", default="adjLinear", choices=LAYERS)
    parser.add_argument("--bits", type=int, default=3, choices=[3, 4])
    parser.add_argument("--model", default="facebook/opt-6.7b", help="HF name of the model in --ckpt")
    parser.add_argument("--ckpt", default=None, help="a run folder of this repo (model.pt), any size, 3 or 4 bits; "
                                                     "default: the 6.7B checkpoints above")
    args = parser.parse_args()

    ids = torch.load(TOKENS, weights_only=True)[:, :128].cuda()
    if args.ckpt is not None:   # this repo's checkpoint of any model, with the repo's loader
        model = load_quantized_opt_model(args.model, OPTModelAdapter(), os.path.join(args.ckpt, "model.pt"),
                                         QuantConfig(bits=args.bits)).eval()
        swap_layers(model, LAYERS[args.layer])
        model.to("cuda")
    elif args.bits == 4:   # this repo's own 4-bit checkpoint, with the repo's loader
        model = load_quantized_opt_model("facebook/opt-6.7b", OPTModelAdapter(), os.path.join(MODEL_DIR4, "model.pt"),
                                         QuantConfig(bits=4)).eval()
        swap_layers(model, LAYERS[args.layer])
        model.to("cuda")
    else:
        model = load_quantized(MODEL_DIR, "cuda")
        swap_layers(model, LAYERS[args.layer])
    torch.cuda.empty_cache()

    decode(model, ids[:, :8]) # warm-up
    all_times = []
    for r in range(5):
        times, nll = decode(model, ids)
        all_times += times
        print(f"round {r + 1}: {1e3 * np.median(times):.2f} ms/token")
    print(f"{torch.cuda.get_device_name()}: {1e3 * np.median(all_times):.2f} ms/token, ppl {np.exp(np.mean(nll)):.2f}")


if __name__ == "__main__":
    main()