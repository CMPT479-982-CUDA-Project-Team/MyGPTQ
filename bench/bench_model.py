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

REPO = os.path.dirname(HERE)
MODEL_DIR = os.path.join(REPO, "resources", "opt-6.7b-w3-g-1")   # simple-gptq-v1 checkpoint (not in git)
TOKENS = os.path.join(REPO, "cache", "c4_val_opt_seq2048.pt")    # tokenized C4 val, same file data_c4.get_c4_eval writes


class OrigQ3Linear(nn.Module):
    """A linear layer that runs the original 3-bit kernel."""

    def __init__(self, ql):
        super().__init__()
        codes = unpack_codes(ql.qweight, 3, ql.in_features)   # (out, in) codes 0..7
        self.mat = pack3(codes.t().contiguous()) # (in*3/32, out): the kernel's layout
        self.scales = ql.scales.view(-1).float()
        self.zeros = ql.zeros.view(-1).float() * self.scales   # the kernel wants zero * scale
        self.bias = ql.bias.float()

    def forward(self, x):
        y = self.bias.clone()                                  # the kernel adds into y
        orig.vecquant3matmul_faster(x.reshape(-1).half(), self.mat, y, self.scales, self.zeros)
        return y.to(x.dtype).reshape(*x.shape[:-1], -1)

WORKSPACE = torch.zeros(16384, device="cuda")
COUNTER = torch.zeros(16384, dtype=torch.int32, device="cuda")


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
    for name, m in list(model.named_modules()):
        if isinstance(m, QuantLinear):
            parent, child = name.rsplit(".", 1)
            setattr(model.get_submodule(parent), child, cls(m))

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
            "adjLinearV2Orig": MyQ3LinearV2Orig}
    parser = argparse.ArgumentParser()
    parser.add_argument("--layer", default="adjLinear", choices=LAYERS)
    args = parser.parse_args()

    ids = torch.load(TOKENS, weights_only=True)[:, :128].cuda()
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