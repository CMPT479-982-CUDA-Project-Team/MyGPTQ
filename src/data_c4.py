# Ported from Ahmed's code: gptq fork, branch experiment_0, commit 8bbfd46
"""
getting only one train shard and one validation shard of allenai/c4 (en)
"""
import gzip
import json
import os
import random

import torch
from huggingface_hub import hf_hub_download

# MyGPTQ: root comes from the MYGPTQ_CACHE_ROOT env var (was hardcoded to "/cs/nmsl-backup/ate2/gptq").
# Unset -> HF default cache for models/datasets, and ./cache for tokenized tensors.
DEFAULT_ROOT = os.environ.get("MYGPTQ_CACHE_ROOT")
C4_REPO = "allenai/c4"
C4_TRAIN_FILE = "en/c4-train.00000-of-01024.json.gz"
C4_VAL_FILE = "en/c4-validation.00000-of-00008.json.gz"


def hf_cache_dir(root=DEFAULT_ROOT):
    return os.path.join(root, "hf_cache") if root else None  # MyGPTQ: None -> HF default cache


def _read_c4_shard(filename, root=DEFAULT_ROOT):
    path = hf_hub_download(
        repo_id=C4_REPO,
        repo_type="dataset",
        filename=filename,
        cache_dir=hf_cache_dir(root),
    )
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line)["text"] for line in f]


def get_tokenizer(model_name, root=DEFAULT_ROOT):
    from transformers import AutoTokenizer

    # GPTQ uses the slow tokenizer for OPT.
    return AutoTokenizer.from_pretrained(
        model_name, use_fast=False, cache_dir=hf_cache_dir(root)
    )


def get_c4_eval(tokenizer, seqlen=2048, nsamples=256, root=DEFAULT_ROOT, cache_name=None):
    """Return a (1, nsamples*seqlen) LongTensor of C4 validation tokens.
    """
    cache_path = None
    if cache_name:
        cache_path = os.path.join(root or ".", "cache", f"{cache_name}_seq{seqlen}.pt")
        if os.path.exists(cache_path):
            ids = torch.load(cache_path)
            return ids[:, : nsamples * seqlen]

    val_docs = _read_c4_shard(C4_VAL_FILE, root)
    enc = tokenizer(" ".join(val_docs[:1100]), return_tensors="pt")
    ids = enc.input_ids[:, : 256 * seqlen]
    if ids.shape[1] < 256 * seqlen:
        raise RuntimeError(f"Only {ids.shape[1]} eval tokens, expected {256 * seqlen}")

    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        torch.save(ids, cache_path)
    return ids[:, : nsamples * seqlen]


def get_c4_calib(tokenizer, nsamples=128, seqlen=2048, seed=0, root=DEFAULT_ROOT):
    """GPTQ calibration set: random seqlen-token windows from C4 train docs."""
    train_docs = _read_c4_shard(C4_TRAIN_FILE, root)
    random.seed(seed)
    samples = []
    while len(samples) < nsamples:
        doc = train_docs[random.randint(0, len(train_docs) - 1)]
        ids = tokenizer(doc, return_tensors="pt").input_ids
        if ids.shape[1] <= seqlen:
            continue
        start = random.randint(0, ids.shape[1] - seqlen - 1)
        inp = ids[:, start : start + seqlen]
        tar = inp.clone()
        tar[:, :-1] = -100
        samples.append((inp, tar))
    return samples


def get_c4_train_eval(tokenizer, nsamples=128, seqlen=2048, seed=0,
                      root=DEFAULT_ROOT, cache_name=None):
    """Return a (1, nsamples*seqlen) LongTensor made of the GPTQ calibration windows.
    """
    cache_path = None
    if cache_name:
        cache_path = os.path.join(
            root or ".", "cache", f"{cache_name}_seq{seqlen}_n{nsamples}_seed{seed}.pt"
        )
        if os.path.exists(cache_path):
            return torch.load(cache_path)

    samples = get_c4_calib(tokenizer, nsamples, seqlen, seed, root)
    ids = torch.cat([inp for inp, _ in samples], dim=1)

    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        torch.save(ids, cache_path)
    return ids
