""" entry point for GPTQ quantization """

import argparse

import torch
import torch.nn as nn

from gptq_core import GPTQ, Quantizer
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
        qw = build_quantized_weight(self.gptq, self.cfg)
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

class GPTQLayerQuantizerCUDA_V0(LayerQuantizer):
    """GPTQ quantization method for a linear layer."""
    def __init__(self, cfg: QuantConfig, layer: nn.Linear, percdamp=0.01, blocksize=128, act_order=False):
        super().__init__(cfg)
        self.percdamp = percdamp
        self.blocksize = blocksize
        self.act_order = act_order
        self.loss = None

    def add_batch(self, input: torch.Tensor, output: torch.Tensor):
        # TODO: Implement
        pass

    def quantize_layer(self, layer: nn.Linear, x: torch.Tensor) -> QuantizedWeight:
        """Quantize a linear layer using GPTQ. x is the input to the layer."""
        # TODO: Implement the GPTQ quantization logic here
        pass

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
    args = p.parse_args()

    run_quantization(
        args, "GPTQ",
        make_method=lambda cfg: GPTQQuantMethod(cfg, nsamples=args.nsamples_train, percdamp=args.percdamp,
                                                blocksize=args.blocksize, act_order=args.act_order),
        needs_calibration=True, act_order=args.act_order,
        extra_info=dict(percdamp=args.percdamp, blocksize=args.blocksize),
    )
