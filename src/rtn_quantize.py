""" entry point for plain RTN quantization """

import argparse

import torch
import torch.nn as nn

from quant_common import (
    QuantConfig, QuantMethod, QuantizedWeight,
    fit_quant_params,
    to_codes, LayerQuantizer,
)

class RTNLayerQuantizer(LayerQuantizer):
    """Plain RTN quantization method for a linear layer."""
    def __init__(self, cfg: QuantConfig):
        super().__init__(cfg)

    def add_batch(self, input: torch.Tensor, output: torch.Tensor):
        # nothing to do for RTN
        pass

    def quantize_layer(self, layer: nn.Linear, x: torch.Tensor) -> QuantizedWeight:
        """Quantize a linear layer using simple RTN."""
        if self.cfg.group_size != -1:
            raise NotImplementedError("RTN supports per-row quantization only (group_size=-1).")
        w = layer.weight.data.float()
        qp = fit_quant_params(w, self.cfg)
        codes = to_codes(w, qp, self.cfg.maxq)
        g_idx = torch.zeros_like(codes[0], dtype=torch.long)  # all columns belong to the same group
        return QuantizedWeight(codes=codes, scale=qp.scale, zero=qp.zero, g_idx=g_idx)

class RTNQuantMethod(QuantMethod):
    """RTN quantization method for a model."""
    def __init__(self, cfg: QuantConfig):
        self.cfg = cfg
        self.needs_calibration = False  # RTN doesn't need calibration
        self.calibration_samples = 0  # Number of samples for calibration

    def for_layer(self, cfg: QuantConfig, layer: nn.Module) -> LayerQuantizer:
        return RTNLayerQuantizer(cfg)

if __name__ == "__main__":
    """
    Usage (from the repo root):
        python src/rtn_quantize.py --models 125m --bits 4 --eval
    """
    from run_utils import add_common_cli_args, run_quantization

    p = argparse.ArgumentParser(description="Round-to-nearest quantization of OPT models")
    add_common_cli_args(p)
    args = p.parse_args()

    run_quantization(args, "RTN", make_method=lambda cfg: RTNQuantMethod(cfg), needs_calibration=False)
