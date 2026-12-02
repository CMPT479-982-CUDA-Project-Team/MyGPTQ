# Ported from Ahmed's code: gptq fork, branch experiment_0, commit 8bbfd46
"""Perplexity over non-overlapping windows (GPTQ formula)."""
import gc
import math

import torch
import torch.nn as nn
from tqdm import tqdm


@torch.no_grad()
def evaluate_ppl(model, input_ids, seqlen, device="cuda"):
    model.eval()
    nsamples = input_ids.numel() // seqlen
    loss_fct = nn.CrossEntropyLoss()
    nll_sum = 0.0

    for i in tqdm(range(nsamples), desc="eval"):
        batch = input_ids[:, i * seqlen : (i + 1) * seqlen].to(device)
        logits = model(batch).logits
        # float32 loss to avoid fp16 overflow
        shift_logits = logits[:, :-1, :].float()
        shift_labels = batch[:, 1:]
        loss = loss_fct(
            shift_logits.reshape(-1, shift_logits.size(-1)), shift_labels.reshape(-1)
        )
        nll_sum += loss.item() * seqlen

    return math.exp(nll_sum / (nsamples * seqlen))


# BIG: new function. Same metric as eval_ppl.evaluate_ppl (mean token NLL over non-overlapping
# seqlen windows, exp at the end), but the model is never on the GPU as a whole. It reuses the
# Catcher trick from gptq_quantize_opt to get block 0's input, then pushes ALL windows through
# block 0, then all through block 1, ... and finally applies the LM head window by window.
@torch.no_grad()
def evaluate_ppl_sequential(model, input_ids, seqlen, dev):
    use_cache = model.config.use_cache
    model.config.use_cache = False
    decoder = model.model.decoder
    layers = decoder.layers
    nsamples = input_ids.numel() // seqlen
    windows = input_ids[:, : nsamples * seqlen].view(nsamples, seqlen)

    pre = [decoder.embed_tokens, decoder.embed_positions]
    pre += [m for m in (decoder.project_in,) if m is not None]
    for m in pre:
        m.to(dev)

    # One CPU buffer, updated in place: window j's output only depends on window j's input.
    hidden = torch.zeros((nsamples, seqlen, model.config.hidden_size),
                         dtype=next(model.parameters()).dtype, device="cpu")
    cache = {"i": 0, "kwargs": None}

    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

        def forward(self, x, **kwargs):
            hidden[cache["i"]] = x
            cache["i"] += 1
            cache["kwargs"] = kwargs
            raise ValueError

    layers[0] = Catcher(layers[0])
    for j in range(nsamples):
        try:
            model(windows[j : j + 1].to(dev))
        except ValueError:
            pass
    layers[0] = layers[0].module
    for m in pre:
        m.cpu()
    kwargs = cache["kwargs"]

    for layer in tqdm(layers, desc="eval (blocks)", unit="block"):
        layer.to(dev)
        for j in range(nsamples):
            hidden[j] = layer(hidden[j : j + 1].to(dev), **kwargs)[0]
        layer.cpu()
        torch.cuda.empty_cache()

    # Head, in the same order as OPTDecoder.forward + OPTForCausalLM.forward.
    post = [m for m in (decoder.final_layer_norm, decoder.project_out) if m is not None]
    post.append(model.lm_head)
    for m in post:
        m.to(dev)
    loss_fct = nn.CrossEntropyLoss()
    nll_sum = 0.0
    for j in tqdm(range(nsamples), desc="eval (LM head)"):
        h = hidden[j : j + 1].to(dev)
        for m in post:
            h = m(h)
        shift_logits = h[:, :-1, :].float()  # float32 loss, as in evaluate_ppl
        shift_labels = windows[j : j + 1, 1:].to(dev)
        loss = loss_fct(shift_logits.reshape(-1, shift_logits.size(-1)), shift_labels.reshape(-1))
        nll_sum += loss.item() * seqlen
    for m in post:
        m.cpu()

    model.config.use_cache = use_cache
    del hidden, cache, kwargs
    gc.collect()
    torch.cuda.empty_cache()
    return math.exp(nll_sum / (nsamples * seqlen))
