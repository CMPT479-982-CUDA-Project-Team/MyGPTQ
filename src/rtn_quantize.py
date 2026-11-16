""" entry point for plain RTN quantization """

import numpy as np
import torch
import torch.nn as nn
from dataclasses import dataclass
import torch.nn.functional as F
import os

from datautils import get_loaders
from opt_model_utils import OPTModelAdapter
from quant_common import QuantConfig, QuantMethod, QuantParams, QuantizedWeight, fit_quant_params, make_quant4_model_from_quantized_weights, to_codes, dequantize, LayerQuantizer, quantize_model

class RTNLayerQuantizer(LayerQuantizer):
    """Plain RTN quantization method for a linear layer."""
    def __init__(self, cfg: QuantConfig):
        super().__init__(cfg)

    def add_batch(self, input: torch.Tensor, output: torch.Tensor):
        # nothing to do for RTN
        pass

    def quantize_layer(self, layer: nn.Linear, x: torch.Tensor) -> QuantizedWeight:
        """Quantize a linear layer using simple RTN."""
        w = layer.weight.data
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

    def for_layer(self, cfg: QuantConfig) -> LayerQuantizer:
        return RTNLayerQuantizer(cfg)

if __name__ == "__main__":
    # Example usage
    model_name = "facebook/opt-1.3b"  # Example model name
    from opt_model_utils import get_opt, print_opt_model_info
    model = get_opt(model_name)
    print_opt_model_info(model)

    opt_adapter = OPTModelAdapter()

    cfg = QuantConfig(bits=4, sym=True)  # Example quantization config
    method = RTNQuantMethod(cfg)

    dataloader, testloader = get_loaders(
        "c4", nsamples=128, seed=123, model=model_name, seqlen=model.seqlen
    )

    print("Quantizing model using RTN...")
    quantized_weights = quantize_model(model, opt_adapter, method, dataloader, torch.device("cuda"), cfg)

    print("Creating quantized model from quantized weights...")
    make_quant4_model_from_quantized_weights(model, opt_adapter, quantized_weights, cfg)

    print("Saving quantized model state dict to output/quantized_model_rtn.pt...")
    # create output directory if it doesn't exist
    os.makedirs("output", exist_ok=True)
    # TODO: save group size and other quantization parameters as well, for loading later
    torch.save(model.state_dict(), "output/quantized_model_rtn_4bit.pt")

    print("All Done.")

