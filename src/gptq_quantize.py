""" entry point for GPTQ quantization """

import torch
import torch.nn as nn
import os
import time

from datautils import get_loaders
from opt_model_utils import OPTModelAdapter
from quant_common import (
    QuantConfig, QuantMethod, QuantizedWeight,
    fit_quant_params,
    make_quant4_model_from_quantized_weights,
    to_codes, LayerQuantizer, quantize_model,
    save_quant_info_to_json
)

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

class GPTQQuantMethod(QuantMethod):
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

class GPTQQuantMethodCUDA(QuantMethod):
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

    print("Quantizing model using GPTQ...")
    start_time = time.time()
    quantized_weights = quantize_model(model, opt_adapter, method, dataloader, torch.device("cuda"), cfg)
    end_time = time.time()
    print(f"Quantization completed in {end_time - start_time:.2f} seconds.")

    print("Creating quantized model from quantized weights...")
    make_quant4_model_from_quantized_weights(model, opt_adapter, quantized_weights, cfg)

    # TODO: save to a folder for each run after code settles down
    checkpoint_path = "output/quantized_model_gptq_4bit.pt"
    info_path = "output/quantized_model_gptq_4bit_info.json"

    print("Saving quantized model state dict to output/quantized_model_gptq_4bit.pt...")
    # create output directory if it doesn't exist
    os.makedirs("output", exist_ok=True)
    torch.save(model.state_dict(), checkpoint_path)

    save_quant_info_to_json("GPTQ", model_name, cfg, checkpoint_path, end_time - start_time, info_path)

    print("All Done.")
