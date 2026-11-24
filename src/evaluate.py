# entry point for evaluation of quantized models

import numpy as np
import torch
import torch.nn as nn
from dataclasses import dataclass
import torch.nn.functional as F
import os

from datautils import get_loaders
from quant_common import (
    QuantConfig,
    load_quantized_opt_model,
    capture_block_inputs
)
from opt_model_utils import OPTModelAdapter, print_opt_model_info

# loads entire model to GPU
@torch.no_grad()
def evaluate_model_perplexity(model, adapter: OPTModelAdapter, dataloader, device):
    testenc = dataloader.input_ids
    seqlen = model.seqlen
    nsamples = testenc.numel() // model.seqlen

    use_cache = model.config.use_cache
    model.config.use_cache = False

    model = model.to(device).eval()
    nlls = []
    with torch.inference_mode():
        for i in range(nsamples):
            ids = testenc[:, i * seqlen:(i + 1) * seqlen].to(device)
            loss = model(ids, labels=ids, use_cache=False).loss   # HF shifts labels internally
            nlls.append(loss.float() * seqlen)

    ppl = torch.exp(torch.stack(nlls).sum() / (nsamples * seqlen))
    print(f"Perplexity: {ppl.item()}")

    model.config.use_cache = use_cache

    return ppl.item()

# run the mdoel block by block for larger models that don't fit in VRAM
@torch.no_grad()
def evaluate_model_perplexity_step_by_step(model, adapter: OPTModelAdapter, dataloader, device):
    testenc = dataloader.input_ids
    nsamples = testenc.numel() // model.seqlen

    # build a list of model inputs for all samples (for capture_block_inputs to work)
    model_inputs = []
    for i in range(nsamples):
        ids = testenc[:, i * model.seqlen:(i + 1) * model.seqlen].to(device)
        model_inputs.append(ids)

    use_cache = model.config.use_cache
    model.config.use_cache = False
    blocks = adapter.blocks(model)

    inps, kwargs = capture_block_inputs(model, adapter, model_inputs, device, nsamples)

    outs = torch.zeros_like(inps)

    for i in range(len(blocks)):
        print(i)
        block = blocks[i].to(device)

        for j in range(nsamples):
            outs[j] = block(inps[j].unsqueeze(0), **kwargs)[0]
        blocks[i] = block.cpu()
        del block
        torch.cuda.empty_cache()
        inps, outs = outs, inps

    # TODO: generalize final layers in ModelAdapter
    if model.model.decoder.final_layer_norm is not None:
        model.model.decoder.final_layer_norm = model.model.decoder.final_layer_norm.to(device)
    if model.model.decoder.project_out is not None:
        model.model.decoder.project_out = model.model.decoder.project_out.to(device)
    model.lm_head = model.lm_head.to(device)

    testenc = testenc.to(device)
    nlls = []
    for i in range(nsamples):
        hidden_states = inps[i].unsqueeze(0)
        if model.model.decoder.final_layer_norm is not None:
            hidden_states = model.model.decoder.final_layer_norm(hidden_states)
        if model.model.decoder.project_out is not None:
            hidden_states = model.model.decoder.project_out(hidden_states)
        lm_logits = model.lm_head(hidden_states)
        shift_logits = lm_logits[:, :-1, :].contiguous()
        shift_labels = testenc[
            :, (i * model.seqlen):((i + 1) * model.seqlen)
        ][:, 1:]
        loss_fct = nn.CrossEntropyLoss()
        loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        neg_log_likelihood = loss.float() * model.seqlen
        nlls.append(neg_log_likelihood)
    ppl = torch.exp(torch.stack(nlls).sum() / (nsamples * model.seqlen))
    print(f"Perplexity: {ppl.item()}")

    model.config.use_cache = use_cache

    return ppl.item()

if __name__ == "__main__":
    # Example usage
    model_name = "facebook/opt-1.3b"  # Example model name
    opt_adapter = OPTModelAdapter()

    quant_cfg = QuantConfig(bits=4, sym=True)

    print("Loading quantized model...")
    quantized_model_path = "output/quantized_model_rtn_4bit.pt"  # Path to the saved quantized model
    model = load_quantized_opt_model(model_name, opt_adapter, quantized_model_path, quant_cfg)

    dataloader, testloader = get_loaders(
        "c4", nsamples=128, seed=123, model=model_name, seqlen=model.seqlen
    )

    # TODO: print correct model info for quantized model (parameter count, etc.)
    print_opt_model_info(model)
    
    print("Evaluating quantized model...")
    # Run perplexity evaluation on the test set
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ppl_whole = evaluate_model_perplexity(model, opt_adapter, testloader, device)
    model.cpu()  # Move model back to CPU to free VRAM
    ppl_step_by_step = evaluate_model_perplexity_step_by_step(model, opt_adapter, testloader, device)

    # run both for implementation correctness debugging
    print(f"Perplexity (whole): {ppl_whole}")
    print(f"Perplexity (step-by-step): {ppl_step_by_step}")
