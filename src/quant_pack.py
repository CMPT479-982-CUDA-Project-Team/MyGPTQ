import json
import os

import torch
import torch.nn as nn
from safetensors.torch import load_file
from transformers import OPTConfig, OPTForCausalLM

FORMAT = "simple-gptq-v1"


def unpack_codes(packed, wbits, cols):
    """(rows, cols*wbits/8) uint8 -> (rows, cols) uint8 codes."""
    rows = packed.shape[0]
    b = packed.view(rows, cols // 8, wbits)          # every wbits bytes hold 8 codes
    word = torch.zeros(rows, cols // 8, dtype=torch.int64, device=packed.device)
    for i in range(wbits):
        word |= b[:, :, i].to(torch.int64) << (8 * i)
    q = torch.empty(rows, cols // 8, 8, dtype=torch.uint8, device=packed.device)
    for k in range(8):
        q[:, :, k] = (word >> (wbits * k)) & ((1 << wbits) - 1)
    return q.view(rows, cols)


class QuantLinear(nn.Module):
    """Holds a quantized layer's saved tensors so load_state_dict can fill them."""

    def __init__(self, in_features, out_features, wbits):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        self.register_buffer("qweight", torch.empty(out_features, in_features * wbits // 8, dtype=torch.uint8))
        self.register_buffer("scales", torch.empty(out_features, 1, dtype=torch.float32))
        self.register_buffer("zeros", torch.empty(out_features, 1, dtype=torch.uint8))
        self.register_buffer("bias", torch.empty(out_features, dtype=torch.float16))


def load_quantized(path, device="cuda"):
    """Rebuild the saved model directly on `device`; quantized layers become QuantLinear."""
    with open(os.path.join(path, "quant_config.json")) as f:
        qcfg = json.load(f)
    assert qcfg["format"] == FORMAT and qcfg["groupsize"] == -1, qcfg

    with torch.device("meta"): # structure only, no memory allocated
        model = OPTForCausalLM(OPTConfig.from_pretrained(path))
        for name in qcfg["modules"]:
            lin = model.get_submodule(name)
            parent, child = name.rsplit(".", 1)
            setattr(model.get_submodule(parent), child,
                    QuantLinear(lin.in_features, lin.out_features, qcfg["wbits"]))

    state = load_file(os.path.join(path, "model.safetensors"), device=device)
    model.load_state_dict(state, strict=False, assign=True)
    model.lm_head.weight = model.model.decoder.embed_tokens.weight  # lm_head was not saved: tied
    return model.eval()
