"""Entry point for evaluating saved quantized models (C4 train/val perplexity, via eval_ppl.evaluate_ppl).

Usage (from the repo root):
    uv run src/evaluate.py output/opt-125m_gptq_w4_g-1
    uv run src/evaluate.py output/*_w4_* --nsamples-eval 4      # several runs; quick check
"""
import argparse
import json
import os

import torch

from data_c4 import DEFAULT_ROOT, get_tokenizer, hf_cache_dir
from opt_model_utils import OPTModelAdapter
from quant_common import QuantConfig, load_quantized_opt_model
from run_utils import add_dequant_kernel_arg, append_csv_rows, eval_rows, load_c4, set_dequant_kernel


def main():
    p = argparse.ArgumentParser(description="Evaluate saved quantized models on C4 train/val PPL")
    p.add_argument("run_dirs", nargs="+", help="run folders written by gptq_quantize.py / rtn_quantize.py")
    p.add_argument("--nsamples-eval", type=int, default=256, help="validation windows")
    p.add_argument("--no-train", action="store_true", help="skip train PPL (the calibration windows)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--sequential", action="store_true",
                   help="evaluate block by block (for models that don't fit on the GPU as a whole)")
    p.add_argument("--out", default="results/quant_c4_ppl.csv", help="CSV, appended per run")
    p.add_argument("--cache-dir", default=DEFAULT_ROOT)
    add_dequant_kernel_arg(p)
    args = p.parse_args()
    set_dequant_kernel(args)

    for run_dir in args.run_dirs:
        with open(os.path.join(run_dir, "info.json")) as f:
            info = json.load(f)
        name = info["model_name"]
        cfg = QuantConfig(bits=info["quantization_bits"], sym=info["quantization_sym"],
                          group_size=info["quantization_group_size"])
        seqlen = info.get("seqlen", 2048)

        model = load_quantized_opt_model(name, OPTModelAdapter(), os.path.join(run_dir, "model.pt"), cfg,
                                         cache_dir=hf_cache_dir(args.cache_dir))
        model.seqlen = seqlen

        # The train split is the calibration set, so rebuild it with the run's own nsamples/seed.
        tokenizer = get_tokenizer(name, args.cache_dir)
        train_ids, val_ids = load_c4(tokenizer, seqlen, info.get("nsamples_train", 128), args.nsamples_eval,
                                     info.get("seed", 0), args.cache_dir, train=not args.no_train)
        splits = ([] if args.no_train else [("train", train_ids)]) + [("val", val_ids)]

        base = dict(model=name, method=info["quantization_method"], params="", wbits=cfg.bits,
                    sym=cfg.sym, groupsize=cfg.group_size, act_order=info.get("act_order", False),
                    quant_seconds=round(info["quantization_time_cost"], 1))
        rows = eval_rows(model, splits, seqlen, args.device, base, sequential=args.sequential)
        append_csv_rows(args.out, rows)
        print(f"{run_dir}: " + "  ".join(f"{r['split']} PPL {r['ppl']:.2f}" for r in rows), flush=True)

        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
