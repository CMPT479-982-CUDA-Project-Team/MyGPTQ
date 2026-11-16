""" entry point for GPTQ quantization """

import numpy as np
import torch
import torch.nn as nn
from dataclasses import dataclass
import torch.nn.functional as F

from datautils import get_loaders
from opt_model_utils import OPTModelAdapter
from quant_common import QuantConfig, QuantParams, QuantizedWeight, fit_quant_params, to_codes, dequantize, LayerQuantizer, quantize_model

class GPTQLayerQuantizer(LayerQuantizer):
    """GPTQ quantization method for a linear layer."""
    def __init__(self, cfg: QuantConfig):
        super().__init__(cfg)

    def add_batch(self, input: torch.Tensor, output: torch.Tensor):
        # TODO: Implement
        pass

    def quantize_layer(self, layer: nn.Linear, x: torch.Tensor) -> QuantizedWeight:
        """Quantize a linear layer using GPTQ. x is the input to the layer."""
        # TODO: Implement the GPTQ quantization logic here
        pass

class GPTQQuantMethod:
    """GPTQ quantization method for a model."""
    def __init__(self, cfg: QuantConfig):
        self.cfg = cfg
        self.needs_calibration = True  # GPTQ needs calibration
        self.calibration_samples = 128  # Number of samples for calibration

    def for_layer(self, cfg: QuantConfig) -> LayerQuantizer:
        return GPTQLayerQuantizer(cfg)

class GPTQLayerQuantizerCUDA(LayerQuantizer):
    """GPTQ quantization method for a linear layer."""
    def __init__(self, cfg: QuantConfig):
        super().__init__(cfg)

    def add_batch(self, input: torch.Tensor, output: torch.Tensor):
        # TODO: Implement
        pass

    def quantize_layer(self, layer: nn.Linear, x: torch.Tensor) -> QuantizedWeight:
        """Quantize a linear layer using GPTQ. x is the input to the layer."""
        # TODO: Implement the GPTQ quantization logic here
        pass

class GPTQQuantMethodCUDA:
    """GPTQ quantization method for a model."""
    def __init__(self, cfg: QuantConfig):
        self.cfg = cfg
        self.needs_calibration = True  # GPTQ needs calibration
        self.calibration_samples = 128  # Number of samples for calibration

    def for_layer(self, cfg: QuantConfig) -> LayerQuantizer:
        return GPTQLayerQuantizerCUDA(cfg)


if __name__ == "__main__":
    # Example usage
    model_name = "facebook/opt-1.3b"  # Example model name
    from opt_model_utils import get_opt, print_opt_model_info
    model = get_opt(model_name)
    print_opt_model_info(model)

    opt_adapter = OPTModelAdapter()

    cfg = QuantConfig(bits=4, sym=True)  # Example quantization config
    method = GPTQQuantMethod(cfg)

    dataloader, testloader = get_loaders(
        "c4", nsamples=128, seed=123, model=model_name, seqlen=model.seqlen
    )

    quantized_weights = quantize_model(model, opt_adapter, method, dataloader, torch.device("cuda"), cfg)
