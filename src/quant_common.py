import gc
import math
from typing import Optional, Protocol
import numpy as np
import torch
import torch.nn as nn
from dataclasses import dataclass
import torch.nn.functional as F

from opt_model_utils import OPTModelAdapter, find_layers, create_blank_opt_model
from gptq_core import Quantizer
from profiler import get_profiler
import quant_cuda

@dataclass(frozen=True)
class QuantConfig:
    bits: int
    sym: bool = False             # use symmetric quantization (zero point fixed at the middle code, (maxq + 1) / 2)?
    group_size: int = -1          # how many columns share the same scale & zero; -1 = not using groups

    @property
    def maxq(self) -> int:
        return 2 ** self.bits - 1

@dataclass
class QuantParams:
    scale: torch.Tensor           # [rows, 1]: grid for one group of columns
    zero: torch.Tensor            # [rows, 1]

def fit_quant_params(w: torch.Tensor, cfg: QuantConfig) -> QuantParams:
    """Min/max grid per row of w ([rows, cols]); range always includes 0.
    Uses gptq_core.Quantizer (same as GPTQ and the reference), computed in fp32."""
    quantizer = Quantizer(cfg.bits, cfg.sym)
    quantizer.find_params(w.float())
    return QuantParams(quantizer.scale, quantizer.zero)

"""Return uint8 codes"""
def to_codes(w: torch.Tensor, qp: QuantParams, maxq: int) -> torch.Tensor:
    return torch.clamp(torch.round(w / qp.scale) + qp.zero, 0, maxq).type(torch.uint8)

def dequantize(codes: torch.Tensor, qp: QuantParams) -> torch.Tensor:
    return qp.scale * (codes - qp.zero)

@dataclass
class QuantizedWeight:
    """What GPTQ returns; everything needed to pack or to evaluate."""
    # TODO: GPTQ quantization should return this
    # TODO: possible to pack together for better memory locality?
    # TODO: how to put in a quantized linear layer for inference? Consider grouping.
    codes: torch.Tensor           # [rows, cols] uint8
    scale: torch.Tensor           # [rows, n_groups]
    zero: torch.Tensor            # [rows, n_groups]
    g_idx: torch.Tensor  # [cols] group index of each column (handles act-order - quantize most significant columns first)

    def to(self, device) -> "QuantizedWeight":
        return QuantizedWeight(codes=self.codes.to(device), scale=self.scale.to(device),
                               zero=self.zero.to(device), g_idx=self.g_idx.to(device))

    def dequantize(self) -> torch.Tensor:
        s = self.scale[:, self.g_idx]
        z = self.zero[:, self.g_idx]
        return s * (self.codes.float() - z)

@dataclass
class QuantizedWeightPacked:
    """Packed quantized weight for save/load/inference."""
    codes: torch.Tensor           # uint8 code. For 4-bit, [rows, cols/2]?
    scale: torch.Tensor           # [rows, n_groups]
    zero: torch.Tensor            # [rows, n_groups]
    g_idx: torch.Tensor  # [cols] group index of each column (handles act-order)

def pack_4bit_quantized_weight(qw: QuantizedWeight) -> QuantizedWeightPacked:
    """Pack a 4-bit quantized weight into a more compact representation."""
    if qw.codes.dtype != torch.uint8:
        raise ValueError("Only 4-bit quantization is supported for packing.")
    if qw.codes.shape[1] % 2 != 0:
        raise ValueError("Number of columns must be even for 4-bit packing.")

    # Pack two 4-bit codes into one uint8
    packed_codes = (qw.codes[:, ::2] << 4) | qw.codes[:, 1::2]

    return QuantizedWeightPacked(
        codes=packed_codes,
        scale=qw.scale,
        zero=qw.zero,
        g_idx=qw.g_idx
    )

def unpack_4bit_quantized_weight(qwp: QuantizedWeightPacked) -> QuantizedWeight:
    """Unpack a 4-bit packed quantized weight back into its original representation."""
    if qwp.codes.dtype != torch.uint8:
        raise ValueError("Only 4-bit packed quantization is supported for unpacking.")

    # Unpack the uint8 codes into two 4-bit codes
    unpacked_codes = torch.zeros((qwp.codes.shape[0], qwp.codes.shape[1] * 2), dtype=torch.uint8, device=qwp.codes.device)
    unpacked_codes[:, ::2] = (qwp.codes >> 4) & 0x0F
    unpacked_codes[:, 1::2] = qwp.codes & 0x0F

    return QuantizedWeight(
        codes=unpacked_codes,
        scale=qwp.scale,
        zero=qwp.zero,
        g_idx=qwp.g_idx
    )

def dequantized_4bit_packed_weight(qwp: QuantizedWeightPacked) -> torch.Tensor:
    """Dequantize a 4-bit packed quantized weight back into float representation."""
    qw = unpack_4bit_quantized_weight(qwp)
    return qw.dequantize()

class QuantizedLinearLayer(nn.Module):
    """A linear layer with quantized weights. Not efficient, just for possible testing."""

    def __init__(self, infeatures, outfeatures, group_size=-1, use_bias=True):
        super().__init__()
        ngroups = 1 if group_size == -1 else math.ceil(infeatures / group_size)
        self.register_buffer('qweight', torch.zeros((outfeatures, infeatures), dtype=torch.uint8))
        self.register_buffer('scales', torch.zeros((outfeatures, ngroups)))
        self.register_buffer('zeros', torch.zeros((outfeatures, ngroups)))
        self.register_buffer('g_idx', torch.zeros(infeatures, dtype=torch.long))
        self.register_buffer('bias', torch.zeros(outfeatures) if use_bias else None)

    @property
    def qweight_obj(self) -> QuantizedWeight:
        """Built from the buffers on each access, so it always follows .to() / load_state_dict()."""
        return QuantizedWeight(codes=self.qweight, scale=self.scales, zero=self.zeros, g_idx=self.g_idx)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.qweight_obj.dequantize()
        return F.linear(x, w, self.bias)

class QuantizedLinearLayerPacked4(nn.Module):
    """A linear layer with packed quantized weights. Dequantizes the whole weight on every call, then F.linear;
    fine for many tokens at once (PPL eval), not for single-token decoding."""
    # Dequantize with the quant_cuda.dequant_4bit_half kernel (fp16 CUDA input only). False = the PyTorch path below,
    # for performance comparisons. Set by the entry points' --no-dequant-kernel.
    use_dequant_kernel = True

    def __init__(self, infeatures, outfeatures, group_size=-1, use_bias=True):
        super().__init__()
        assert infeatures % 2 == 0
        ngroups = 1 if group_size == -1 else math.ceil(infeatures / group_size)
        self.register_buffer('qweight', torch.zeros((outfeatures, infeatures // 2), dtype=torch.uint8))
        self.register_buffer('scales', torch.zeros((outfeatures, ngroups)))
        self.register_buffer('zeros', torch.zeros((outfeatures, ngroups)))
        self.register_buffer('g_idx', torch.zeros(infeatures, dtype=torch.long))
        self.register_buffer('bias', torch.zeros(outfeatures) if use_bias else None)

    def set_quantized_weight(self, qw: QuantizedWeight):
        """Set the quantized weight from a QuantizedWeight object."""
        qwp = pack_4bit_quantized_weight(qw)
        self.qweight.copy_(qwp.codes)
        self.scales.copy_(qwp.scale)
        self.zeros.copy_(qwp.zero)
        self.g_idx.copy_(qwp.g_idx)

    @property
    def qweight_obj(self) -> QuantizedWeightPacked:
        """Built from the buffers on each access, so it always follows .to() / load_state_dict()."""
        return QuantizedWeightPacked(codes=self.qweight, scale=self.scales, zero=self.zeros, g_idx=self.g_idx)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_dequant_kernel and x.is_cuda and x.dtype == torch.float16:
            # packed codes -> fp16 weight in one pass; same values as the line below
            w = quant_cuda.dequant_4bit_half(self.qweight, self.scales, self.zeros, self.g_idx)
        else:
            w = unpack_4bit_quantized_weight(self.qweight_obj).dequantize().to(x.dtype)
        bias = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w, bias)

class LayerQuantizer(Protocol):
    """Abstraction of quantization methods for a linear layer. Holds intermediate data it may need."""
    def __init__(self, cfg: QuantConfig):
        self.cfg = cfg

    """Add a batch of input and output tensors to the quantizer for this layer. This is used to collect statistics for quantization."""
    def add_batch(self, input: torch.Tensor, output: torch.Tensor): ...

    """Quantize a linear layer using GPTQ or other methods. x is the input to the layer, if needed for quantization."""
    def quantize_layer(self, layer: nn.Linear, x: Optional[torch.Tensor]) -> QuantizedWeight: ...

class QuantMethod(Protocol):
    needs_calibration: bool
    calibration_samples: int = 0  # input samples to use for calibration (if needed by quantization method)

    """Return a LayerQuantizer for the given linear layer and quantization configuration."""
    def for_layer(self, cfg: QuantConfig, layer: nn.Module) -> LayerQuantizer: ...

@torch.no_grad()
def capture_block_inputs(model: nn.Module, adapter: OPTModelAdapter, dataloader, dev, nsamples, act_device=None) -> tuple[tuple, dict]:
    """Capture the inputs to the first block of the model. Returns input tenser X and a dict of kwargs (e.g., attention_mask) to pass to the block.
    act_device: where to keep X (default: dev). Use "cpu" for models whose activations don't fit next to a block
    on the GPU (from Ahmed's run_gptq_c4_big.py)."""
    blocks = adapter.blocks(model)
    if not blocks:
        raise ValueError("Model has no blocks to capture inputs from.")

    pre_block_modules = adapter.pre_block_modules(model)
    for module in pre_block_modules:
        module.to(dev)
    blocks[0].to(dev)

    dtype = next(iter(model.parameters())).dtype
    inps = torch.zeros(
        (nsamples, model.seqlen, model.config.hidden_size), dtype=dtype, device=act_device or dev
    )
    cache = {'i': 0, 'inps': inps} # inps is reached through cache, so it can be dropped from the Catcher below
    captured_kwargs = {}

    # YHB: trick for capturing the input to the first layer of the model, and storing it in `inps`
    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module
        def forward(self, inp, **kwargs):
            #inps[cache['i']] = inp
            #cache['i'] += 1
            #cache['attention_mask'] = kwargs['attention_mask']
            cache['inps'][cache['i']] = inp
            cache['i'] += 1
            captured_kwargs.update(kwargs)
            raise ValueError
    blocks[0] = Catcher(blocks[0])
    try:
        for batch in dataloader:
            try:
                model(batch[0].to(dev))
            except ValueError:
                pass
    finally:
        blocks[0] = blocks[0].module
    # The local Catcher class stays alive until the next gc (it is in a ref cycle), and so does everything its
    # forward() refers to. Without this, the first `inps` buffer would stay on the GPU for the whole quantization.
    cache.clear()

    blocks[0] = blocks[0].cpu()
    for module in pre_block_modules:
        module.cpu() # note: this is inplace, no need to assign back to model
    torch.cuda.empty_cache()

    return (inps, captured_kwargs)

def run_block(block: nn.Module, inps: torch.Tensor, outs: torch.Tensor, kwargs: dict, dev=None) -> torch.Tensor:
    """Run a block of the model on the given inputs and kwargs. Returns a stacked output tensor.
    If inps/outs live on the CPU, each sample is copied to dev (the block's device) and the result back.
    outs=None: discard the outputs (calibration pass, where only the forward hooks matter)."""
    for i in range(inps.shape[0]):
        out = block(inps[i].unsqueeze(0).to(dev or inps.device), **kwargs)[0]
        if outs is not None:
            outs[i] = out
    return outs

@torch.no_grad()
def quantize_model(model: nn.Module, adapter: OPTModelAdapter, method: QuantMethod, dataloader, dev, cfg: QuantConfig, act_device=None,
                   pack=False) -> dict[str, QuantizedWeight]:
    """Quantize all linear layers in the model using the specified quantization configuration. Returns a dict of QuantizedWeight.
    act_device: where to keep the calibration activations (default: dev; "cpu" saves 2 x nsamples x seqlen x hidden
    fp16 of VRAM at the cost of one host<->device copy per sample per pass).
    pack: replace each block's linear layers with QuantizedLinearLayerPacked4 as soon as the block is done, and return an
    empty dict. Host RAM then grows by ~0.56 bytes per weight instead of 3 (the dequantized fp16 weight + the uint8 codes),
    e.g. ~16 GiB instead of ~83 GiB for OPT-30B. Same result as make_quant4_model_from_quantized_weights afterwards."""
    
    use_cache = model.config.use_cache
    model.config.use_cache = False
    blocks = adapter.blocks(model)

    prof = get_profiler()
    inps, kwargs = None, None
    if method.needs_calibration:
        prof.begin_event("capture_inputs")
        inps, kwargs = capture_block_inputs(model, adapter, dataloader, dev, method.calibration_samples, act_device)  # the generic Catcher
        prof.end_event("capture_inputs")

    # VRAM: `outs` is only allocated for the requant forward pass, so it doesn't sit next to the Hessians and the
    # Cholesky temporaries while the block is being quantized (2.5 GiB for OPT-13B; that was the OOM peak).
    outs = None

    results = {} # dict of QuantizedWeight
    for i in range(len(blocks)):
        prof.begin_event("block")
        block = blocks[i].to(dev)
        linear_layers = adapter.linear_sublayers(block)
        layer_quantizers = {name: method.for_layer(cfg, layer) for name, layer in linear_layers.items()}

        # collect calibration data for this block if needed (passed to the layer_quantizers we just created)
        if method.needs_calibration:
            # YHB: hook for adding a batch of input data to the LayerQuantizer objects for this block
            def add_batch(name):
                def tmp(_, inp, out):
                    prof.begin_event("add_batch")
                    layer_quantizers[name].add_batch(inp[0].data, out.data)
                    prof.end_event("add_batch")
                return tmp
            handles = []
            for name in linear_layers:
                # YHB: forward hook: called when the forward pass of the layer is done
                handles.append(linear_layers[name].register_forward_hook(add_batch(name)))
            # YHB: run the forward pass of the layer for all calibration data
            # YHB: the forward hook will be called for each sub layer, and the input data will be added to the LayerQuantizer object
            prof.begin_event("calib_forward") # includes the add_batch hooks (Hessian accumulation)
            run_block(block, inps, None, kwargs, dev) # outputs unused: the requant pass below recomputes them
            prof.end_event("calib_forward")
            for h in handles:
                h.remove()

        # YHB: Run quantization main algorithm for all sub layers of the current layer
        # YHB: Note:  when quantizing the sub layers of a layer, the input X of each sub layer
        #             (except the first one, which is from the quantized rerun of the previous 
        #             layer) are calculated using the unquantized weight matrices of previous sub 
        #             layers in this layer
        packed_layers = {} # pack=True: QuantizedLinearLayerPacked4 (CPU) for each linear layer, swapped in after the requant pass
        for name, linear_layer in linear_layers.items():
            print(i, name)
            print('Quantizing ...')
            layer_quantizer = layer_quantizers[name]
            prof.begin_event(f"quantize/{name}")
            quantized_weight = layer_quantizer.quantize_layer(linear_layer, inps)
            prof.end_event(f"quantize/{name}")
            linear_layer.weight.data = quantized_weight.dequantize().to(linear_layer.weight.dtype)
            if pack:
                prof.begin_event("pack")
                packed_layers[name] = make_quant4_layer(linear_layer, cfg)
                packed_layers[name].set_quantized_weight(quantized_weight)
                prof.end_event("pack")
            else:
                # keep results on CPU
                results[f'model.decoder.layers.{i}.{name}'] = quantized_weight.to('cpu') # TODO: remove magic string

        # YHB: rerun the block for all samples with the quantized weights, and collect the output for the next layer
        prof.begin_event("requant_forward")
        outs = run_block(block, inps, torch.empty_like(inps), kwargs, dev) if method.needs_calibration else None
        prof.end_event("requant_forward")
        for name, packed_layer in packed_layers.items():
            replace_sublayer(block, name, packed_layer) # the nn.Linear (dequantized fp16 weight) is dropped here
        del packed_layers
        blocks[i] = block.cpu()
        del block
        del layer_quantizers
        torch.cuda.empty_cache()
        prof.end_event("block")

        inps, outs = outs, None # free the old inputs before the next block's Hessians are allocated

    model.config.use_cache = use_cache
    # The Catcher closure keeps `inps` alive (local class -> ref cycle) until the next gc,
    # which would pin ~nsamples*seqlen*hidden fp16 on the GPU during eval (1.3 GB for 2.7b).
    del inps, outs, kwargs
    gc.collect()
    torch.cuda.empty_cache()

    return results

def make_quant4_layer(linear: nn.Linear, cfg: QuantConfig) -> QuantizedLinearLayerPacked4:
    """An empty QuantizedLinearLayerPacked4 (on the CPU) with the shape and bias of the given linear layer."""
    quantized_layer = QuantizedLinearLayerPacked4(linear.in_features, linear.out_features, group_size=cfg.group_size, use_bias=linear.bias is not None)
    if linear.bias is not None:
        quantized_layer.bias.data.copy_(linear.bias.data)
    return quantized_layer

def replace_sublayer(module: nn.Module, name: str, new_layer: nn.Module):
    """Replace the sub-module `name` (e.g. 'self_attn.q_proj') of module with new_layer."""
    parent_name, _, attr = name.rpartition('.')
    setattr(module.get_submodule(parent_name), attr, new_layer)

"""Replace the linear layers in the model with QuantizedLinearLayerPacked4 layers, for save & load."""
def make_quant4_model(model, adapter: OPTModelAdapter, cfg: QuantConfig):
    for i, block in enumerate(adapter.blocks(model)):
        for name, linear in adapter.linear_sublayers(block).items():
            replace_sublayer(block, name, make_quant4_layer(linear, cfg))

def make_quant4_model_from_quantized_weights(model, adapter: OPTModelAdapter, quantized_weights: dict[str, QuantizedWeight], cfg: QuantConfig):
    make_quant4_model(model, adapter, cfg)
    quantized_layers = find_layers(model, QuantizedLinearLayerPacked4)
    print(f"Found {len(quantized_layers)} QuantizedLinearLayerPacked4 layers in the model.")
    print(f"Found {len(quantized_weights)} quantized weights in the quantized_weights dict.")
    print("Packing...")
    for name, quantized_layer in quantized_layers.items():
        print(f"Setting quantized weight for layer '{name}'")
        if name not in quantized_weights:
            raise ValueError(f"Quantized weight for layer '{name}' not found in quantized_weights.")
        quantized_layer.set_quantized_weight(quantized_weights[name])
    print("Done packing quantized weights into QuantizedLinearLayerPacked4 layers.")

def load_quantized_opt_model(model_name, adapter: OPTModelAdapter, checkpoint_path: str, cfg: QuantConfig, cache_dir=None):
    """Load a quantized model from a file. The model must use QuantizedLinearLayerPacked4 layers."""

    # 1. create a blank model with the given architecture
    model = create_blank_opt_model(model_name, default_dtype=torch.float16, cache_dir=cache_dir)

    # 2. make the model use quantized layers
    model = model.eval()
    # make_quant4_models already takes care of this
    #layers = find_layers(model, layer_type=nn.Linear)
    # TODO: use adapter to find the unquantized layers instead of hardcoding the names?
    #for name in ['model.decoder.project_out', 'model.decoder.project_in', 'lm_head']:
    #    if name in layers:
    #        del layers[name]
    make_quant4_model(model, adapter, cfg)

    # 3. load the quantized model state dict
    state_dict = torch.load(checkpoint_path, map_location='cpu')
    model.load_state_dict(state_dict)
    model.seqlen = model.config.max_position_embeddings
    return model

def save_quant_info_to_json(method_name: str, model_name: str, cfg: QuantConfig, checkpoint_path: str, time_cost: float, output_json_path: str, extra: Optional[dict] = None):
    """Save quantization info to a JSON file. `extra` holds run options (seqlen, seed, method options, ...)."""
    import json
    import time
    import torch
    import hashlib

    # compute sha256 hash of the saved model file
    sha256 = hashlib.sha256()
    with open(checkpoint_path, "rb") as f:
        while True:
            data = f.read(65536)  # read in 64kb chunks
            if not data:
                break
            sha256.update(data)

    # save cfg and stats as JSON
    gpu_model = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A"
    stats = {
        "model_name": model_name,
        "quantization_method": method_name,
        "quantization_bits": cfg.bits,
        "quantization_sym": cfg.sym,
        "quantization_maxq": cfg.maxq,
        "quantization_group_size": cfg.group_size,
        "quantization_time_cost": time_cost,
        "GPU": gpu_model,
        "checkpoint_sha256": sha256.hexdigest(),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
        **(extra or {}),
    }
    with open(output_json_path, "w") as f:
        json.dump(stats, f, indent=4)