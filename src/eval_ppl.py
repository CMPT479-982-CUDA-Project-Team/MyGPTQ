# Ported from Ahmed's code: gptq fork, branch experiment_0, commit 8bbfd46
"""Perplexity over non-overlapping windows (GPTQ formula)."""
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
