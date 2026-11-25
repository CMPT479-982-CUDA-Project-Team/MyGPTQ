# Ported from Ahmed's code: gptq fork, branch experiment_0, commit 8bbfd46
"""Measure C4 train/val perplexity for several OPT sizes (FP16 baseline).

train = the GPTQ calibration windows (nsamples-train random seqlen windows, C4 train shard)
val   = the GPTQ validation protocol (nsamples-eval windows, C4 validation shard)

Usage:
    uv_opt
    python run_c4_ppl.py                                   # 125m, 350m, 1.3b, 2.7b
    python run_c4_ppl.py --models 125m 1.3b                # pick sizes
    python run_c4_ppl.py --models 125m --nsamples-eval 4 --nsamples-train 4   # smoke test
"""
import argparse
import csv
import gc
import os
import time

import torch
from transformers import OPTForCausalLM

from data_c4 import DEFAULT_ROOT, get_c4_eval, get_c4_train_eval, get_tokenizer, hf_cache_dir
from eval_ppl import evaluate_ppl

DEFAULT_MODELS = ["opt-125m", "opt-350m", "opt-1.3b", "opt-2.7b"]
CSV_FIELDS = ["model", "params", "seqlen", "split", "nwindows", "ppl", "seconds"]


def resolve(name):
    """'1.3b' / 'opt-1.3b' -> 'facebook/opt-1.3b'; full HF ids pass through."""
    if "/" in name:
        return name
    if not name.startswith("opt-"):
        name = "opt-" + name
    return "facebook/" + name


def append_rows(path, rows):
    new = not os.path.exists(path)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if new:
            w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    p.add_argument("--seqlen", type=int, default=2048)
    p.add_argument("--nsamples-eval", type=int, default=256)
    p.add_argument("--nsamples-train", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default="results/c4_ppl.csv", help="CSV, appended per model")
    p.add_argument("--cache-dir", default=DEFAULT_ROOT,
                   help="root for hf_cache/ (model + C4 shards) and cache/ (tokenized eval)")
    args = p.parse_args()

    models = [resolve(m) for m in args.models]
    seqlen = args.seqlen

    # OPT sizes share one tokenizer, so load it and the token tensors once.
    tokenizer = get_tokenizer(models[0], args.cache_dir)
    train_ids = get_c4_train_eval(tokenizer, args.nsamples_train, seqlen, args.seed,
                                  args.cache_dir, "c4_train_opt")
    val_ids = get_c4_eval(tokenizer, seqlen, args.nsamples_eval, args.cache_dir, "c4_val_opt")
    splits = [("train", train_ids), ("val", val_ids)]
    print(f"seqlen={seqlen} train_windows={train_ids.numel() // seqlen} "
          f"val_windows={val_ids.numel() // seqlen}")

    summary = []
    for name in models:
        model = OPTForCausalLM.from_pretrained(
            name, torch_dtype=torch.float16, cache_dir=hf_cache_dir(args.cache_dir)
        ).to(args.device)
        assert model.config.max_position_embeddings >= seqlen, (
            f"{name}: max_position_embeddings={model.config.max_position_embeddings} < {seqlen}"
        )
        params = sum(t.numel() for t in model.parameters())

        rows = []
        for split, ids in splits:
            t0 = time.time()
            ppl = evaluate_ppl(model, ids, seqlen, args.device)
            rows.append(dict(model=name, params=params, seqlen=seqlen, split=split,
                             nwindows=ids.numel() // seqlen, ppl=round(ppl, 4),
                             seconds=round(time.time() - t0, 1)))
        append_rows(args.out, rows)

        ppls = {r["split"]: r["ppl"] for r in rows}
        summary.append((name, params, ppls["train"], ppls["val"]))
        print(f"{name}: train PPL {ppls['train']:.2f}  val PPL {ppls['val']:.2f}  "
              f"({sum(r['seconds'] for r in rows):.1f}s)")

        del model
        gc.collect()
        torch.cuda.empty_cache()

    print(f"\n{'model':<24}{'params':>10}{'train PPL':>12}{'val PPL':>12}")
    for name, params, tr, va in summary:
        print(f"{name:<24}{params / 1e6:>9.0f}M{tr:>12.2f}{va:>12.2f}")
    print(f"\nrows appended to {args.out}")


if __name__ == "__main__":
    main()
