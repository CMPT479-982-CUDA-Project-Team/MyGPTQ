""" entry point for GPTQ quantization """

import torch
import torch.nn as nn
import os
import time

from datautils import get_loaders
from opt_model_utils import OPTModelAdapter
from gptq_core import GPTQ, Quantizer
from quant_common import (
    QuantConfig, QuantMethod, QuantizedWeight, QuantParams,
    make_quant4_model_from_quantized_weights,
    to_codes, LayerQuantizer, quantize_model,
    save_quant_info_to_json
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

    def for_layer(self, cfg: QuantConfig, layer: nn.Linear) -> LayerQuantizer:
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
