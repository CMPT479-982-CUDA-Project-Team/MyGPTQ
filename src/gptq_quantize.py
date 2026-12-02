""" entry point for GPTQ quantization """

import argparse
import os

# Must be set before torch initializes CUDA. The big Hessian-sized buffers (3 GiB for the OPT-30B fc2) alternate with
# the activation buffers and many small allocations; without expandable segments the cache fragments and a 30B run
# OOMs with ~2-3 GiB "reserved but unallocated". An explicit PYTORCH_CUDA_ALLOC_CONF in the environment wins.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn as nn

from gptq_core import GPTQ, Quantizer, cholesky_inverse_upper
from profiler import get_profiler
from quant_common import (
    QuantConfig, QuantMethod, QuantizedWeight, QuantParams,
    to_codes, LayerQuantizer,
)

def build_quantized_weight(gptq: GPTQ, cfg: QuantConfig) -> QuantizedWeight:
    """Turn the result of gptq_core.GPTQ.quantize() into a QuantizedWeight object (codes + per-group params)."""
    Q = gptq.Q # [rows, cols] fp32, original column order
    cols = Q.shape[1]
    scale = torch.cat([s for s, _ in gptq.group_params], dim=1)   # [rows, n_groups]
    zero = torch.cat([z for _, z in gptq.group_params], dim=1)    # [rows, n_groups]
    if cfg.group_size == -1:
        g_idx = torch.zeros(cols, dtype=torch.long, device=Q.device)
    else:
        # Groups are formed from consecutive columns in quantization order, which is the permuted
        # order under act_order: the column at position p belongs to group p // group_size.
        g = torch.arange(cols, device=Q.device) // cfg.group_size
        g_idx = torch.empty_like(g)
        g_idx[gptq.perm if gptq.perm is not None else slice(None)] = g
    # Q == scale * (code - zero) exactly, so rounding recovers the integer codes.
    codes = to_codes(Q, QuantParams(scale[:, g_idx], zero[:, g_idx]), cfg.maxq)
    return QuantizedWeight(codes=codes, scale=scale, zero=zero, g_idx=g_idx)

class GPTQLayerQuantizer(LayerQuantizer):
    """GPTQ quantization for a linear layer (currently a wrapper around gptq_core.GPTQ)"""
    def __init__(self, cfg: QuantConfig, layer: nn.Linear, percdamp=0.01, blocksize=128, act_order=False):
        super().__init__(cfg)
        self.gptq = GPTQ(layer) # allocates the [cols, cols] Hessian on the layer's device
        self.percdamp = percdamp
        self.blocksize = blocksize
        self.act_order = act_order
        self.loss = None

    def add_batch(self, input: torch.Tensor, output: torch.Tensor):
        self.gptq.add_batch(input) # output isn't needed by GPTQ

    def quantize_layer(self, layer: nn.Linear, x: torch.Tensor) -> QuantizedWeight:
        """Quantize a linear layer using GPTQ. Uses the Hessian collected by add_batch; x is unused."""
        assert layer is self.gptq.layer
        self.loss = self.gptq.quantize(Quantizer(self.cfg.bits, self.cfg.sym), self.blocksize,
                                       self.percdamp, self.cfg.group_size, self.act_order)
        print(f'error {self.loss:.4f}')
        get_profiler().begin_event("build_qweight")
        qw = build_quantized_weight(self.gptq, self.cfg)
        get_profiler().end_event("build_qweight")
        self.gptq.Q = None # free the fp32 copy
        return qw

class GPTQQuantMethod(QuantMethod):
    """GPTQ quantization method for a model."""
    def __init__(self, cfg: QuantConfig, nsamples=128, percdamp=0.01, blocksize=128, act_order=False):
        self.cfg = cfg
        self.needs_calibration = True  # GPTQ needs calibration
        self.calibration_samples = nsamples  # Number of samples for calibration
        self.percdamp = percdamp
        self.blocksize = blocksize
        self.act_order = act_order

    def for_layer(self, cfg: QuantConfig, layer: nn.Linear) -> LayerQuantizer:
        return GPTQLayerQuantizer(cfg, layer, self.percdamp, self.blocksize, self.act_order)

import quant_cuda

class GPTQLayerQuantizerCUDA_V0(LayerQuantizer):
    """GPTQ quantization method for a linear layer."""
    kernel_version = "v0" # calls quant_cuda.gptq_quant_4bit_{kernel_version}[_groups]

    def __init__(self, cfg: QuantConfig, layer: nn.Linear, percdamp=0.01, blocksize=128, act_order=False):
        super().__init__(cfg)
        # TODO: have standalone hessian accumulation instead of using a GPTQ object
        self.gptq = GPTQ(layer) # allocates the [cols, cols] Hessian on the layer's device
        self.percdamp = percdamp
        self.blocksize = blocksize
        self.act_order = act_order
        self.loss = None

    def add_batch(self, input: torch.Tensor, output: torch.Tensor):
        self.gptq.add_batch(input) # output isn't needed by GPTQ

    def quantize_layer(self, layer: nn.Linear, x: torch.Tensor) -> QuantizedWeight:
        """Quantize a linear layer using GPTQ. x is the input to the layer."""
        # TODO: Implement the GPTQ quantization logic here
        # TODO: support FP16 input
        prof = get_profiler()
        prof.begin_event("hessian_prep")
        W = layer.weight.data.clone().float()
        H = self.gptq.H
        del self.gptq.H # like gptq_core: the Hessian is freed once the local H is replaced by its Cholesky factors below
        # copied from gptq_core
        dead = torch.diag(H) == 0
        H[dead, dead] = 1
        W[:, dead] = 0

        quantizer = Quantizer(self.cfg.bits, self.cfg.sym)
        quantizer.find_params(W)

        #if act_order:
        #    perm = torch.argsort(torch.diag(H), descending=True)
        #    W, H = W[:, perm], H[perm][:, perm]
        #self.perm = perm if act_order else None  # MyGPTQ: needed to map groups back to columns

        idx = torch.arange(self.gptq.cols, device=W.device)
        H[idx, idx] += self.percdamp * torch.mean(torch.diag(H))
        prof.end_event("hessian_prep")
        prof.begin_event("cholesky_inv")
        Hinv = cholesky_inverse_upper(H)  # same result as cholesky -> cholesky_inverse -> cholesky(upper=True), less VRAM
        del H # cholesky_inverse_upper overwrote it; free it before the kernel runs
        prof.end_event("cholesky_inv")

        prof.begin_event("kernel")
        if self.cfg.group_size == -1:
            gptq_quant_4bit = getattr(quant_cuda, f"gptq_quant_4bit_{self.kernel_version}")
            q_code = gptq_quant_4bit(W, quantizer.scale.contiguous(), quantizer.zero.contiguous(), Hinv)
            scale, zero = quantizer.scale, quantizer.zero
            g_idx = torch.zeros(self.gptq.cols, dtype=torch.long, device=W.device)
        else:
            # the kernel fits each group's grid itself (on the error-compensated weights, like gptq_core),
            # so quantizer above is unused here. Groups must line up with the kernel's lazy batches (128 columns).
            assert self.cfg.group_size == 128, f"CUDA {self.kernel_version} kernel only supports --groupsize 128"
            gptq_quant_4bit_groups = getattr(quant_cuda, f"gptq_quant_4bit_{self.kernel_version}_groups")
            q_code, scale, zero = gptq_quant_4bit_groups(W, Hinv, self.cfg.sym) # scale/zero: [rows, n_groups]
            g_idx = torch.arange(self.gptq.cols, device=W.device) // self.cfg.group_size
        prof.end_event("kernel")
        return QuantizedWeight(codes=q_code, scale=scale, zero=zero, g_idx=g_idx)

class GPTQQuantMethodCUDA_V0(QuantMethod):
    """GPTQ quantization method for a model."""
    def __init__(self, cfg: QuantConfig, nsamples=128, percdamp=0.01, blocksize=128, act_order=False):
        self.cfg = cfg
        self.needs_calibration = True  # GPTQ needs calibration
        self.calibration_samples = nsamples  # Number of samples for calibration
        self.percdamp = percdamp
        self.blocksize = blocksize
        self.act_order = act_order

    def for_layer(self, cfg: QuantConfig, layer: nn.Linear) -> LayerQuantizer:
        return GPTQLayerQuantizerCUDA_V0(cfg, layer, self.percdamp, self.blocksize, self.act_order)

class GPTQLayerQuantizerCUDA_V1(GPTQLayerQuantizerCUDA_V0):
    """Same as CUDA_V0, with the v1 kernel (2d blocks, shared memory)."""
    kernel_version = "v1"

class GPTQQuantMethodCUDA_V1(GPTQQuantMethodCUDA_V0):
    """GPTQ quantization method for a model, with the v1 kernel."""
    def for_layer(self, cfg: QuantConfig, layer: nn.Linear) -> LayerQuantizer:
        return GPTQLayerQuantizerCUDA_V1(cfg, layer, self.percdamp, self.blocksize, self.act_order)


if __name__ == "__main__":
    """
    Usage (from the repo root):
        python src/gptq_quantize.py                                    # 125m..2.7b, 4/3 bits
        python src/gptq_quantize.py --models 125m --bits 4 --eval      # quantize + train/val C4 PPL
        python src/gptq_quantize.py --models 125m --bits 4 --nsamples-train 8 --nsamples-eval 4 --eval  # smoke test
        python src/gptq_quantize.py --models 125m --bits 16 4 --eval   # 16 = FP16 baseline (no quant)
    """
    from run_utils import add_common_cli_args, run_quantization

    p = argparse.ArgumentParser(description="GPTQ quantization of OPT models")
    add_common_cli_args(p)
    p.add_argument("--act-order", action="store_true", help="quantize columns by decreasing diag(H)")
    p.add_argument("--percdamp", type=float, default=0.01)
    p.add_argument("--blocksize", type=int, default=128)
    p.add_argument("--method", type=str, default="torch", choices=["cuda_v0", "cuda_v1", "torch"], help="quantization method")
    args = p.parse_args()
    method_name = ""

    if args.method == "cuda_v0":
        method_name = "GPTQ_CUDA_V0"
        make_method = lambda cfg: GPTQQuantMethodCUDA_V0(cfg, nsamples=args.nsamples_train, percdamp=args.percdamp,
                                                        blocksize=args.blocksize, act_order=args.act_order)
    elif args.method == "cuda_v1":
        method_name = "GPTQ_CUDA_V1"
        make_method = lambda cfg: GPTQQuantMethodCUDA_V1(cfg, nsamples=args.nsamples_train, percdamp=args.percdamp,
                                                        blocksize=args.blocksize, act_order=args.act_order)
    else:
        method_name = "GPTQ_TORCH"
        make_method = lambda cfg: GPTQQuantMethod(cfg, nsamples=args.nsamples_train, percdamp=args.percdamp,
                                                    blocksize=args.blocksize, act_order=args.act_order)
    # suffix only in the CSV label; the run folder name already ends in _g{groupsize}
    csv_method_name = method_name + ("_NO_GROUP" if args.groupsize == -1 else f"_G{args.groupsize}")

    run_quantization(
        args, method_name,
        make_method=make_method,
        needs_calibration=True, act_order=args.act_order,
        extra_info=dict(percdamp=args.percdamp, blocksize=args.blocksize),
        csv_method_name=csv_method_name,
    )
