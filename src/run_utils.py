"""Shared CLI / sweep / CSV helpers for the quantization and evaluation entry points.

resolve_model_name() and append_csv_rows() are ported from Ahmed's code in run_gptq_c4.py. add_common_cli_args() and run_quantization()
are adapted from that file's main(), using MyGPTQ's quantize_model (with packing) -> save path instead of
its in-place sequential driver.
"""
import argparse
import csv
import gc
import os
import time

import torch

from benchmarkutils import QuantizationTracker, TimingCSV
from data_c4 import DEFAULT_ROOT, get_c4_eval, get_c4_train_eval, get_tokenizer, hf_cache_dir
from eval_ppl import evaluate_ppl, evaluate_ppl_sequential
from opt_model_utils import OPTModelAdapter, get_opt
from profiler import Profiler, set_profiler
from quant_common import (
    QuantConfig, QuantizedLinearLayerPacked4, quantize_model, save_quant_info_to_json,
)

DEFAULT_MODELS = ["opt-125m", "opt-350m", "opt-1.3b", "opt-2.7b"]
DEFAULT_BITS = [4, 3]  # TODO: fully support 3-bit
# Ahmed's CSV_FIELDS plus "method" and "sym".
CSV_FIELDS = ["model", "method", "params", "wbits", "sym", "groupsize", "act_order", "split",
              "nwindows", "ppl", "quant_seconds", "eval_seconds"]


def resolve_model_name(name):
    """'1.3b' / 'opt-1.3b' -> 'facebook/opt-1.3b'; full HF ids pass through."""
    if "/" in name:
        return name
    if not name.startswith("opt-"):
        name = "opt-" + name
    return "facebook/" + name


def append_csv_rows(path, rows, fields=CSV_FIELDS):
    new = not os.path.exists(path)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new:
            w.writeheader()
        w.writerows(rows)


def bits_arg(s):
    b = int(s)
    if b != 16 and not 2 <= b <= 4:
        raise argparse.ArgumentTypeError("bits must be 2-4 (packing is 4-bit), or 16 for the FP16 baseline")
    return b


def add_dequant_kernel_arg(p):
    p.add_argument("--no-dequant-kernel", action="store_true",
                   help="evaluate the packed 4-bit layers with the PyTorch unpack + dequantize path instead of the "
                        "quant_cuda.dequant_4bit_half kernel (for performance comparisons)")


def set_dequant_kernel(args):
    QuantizedLinearLayerPacked4.use_dequant_kernel = not args.no_dequant_kernel


def add_common_cli_args(p):
    """Options shared by all quantization entry points (from run_gptq_c4.py)."""
    p.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    p.add_argument("--bits", nargs="+", type=bits_arg, default=DEFAULT_BITS,
                   help="weight bit widths (2-4); 16 = FP16 baseline, no quantization (only with --eval)")
    p.add_argument("--groupsize", type=int, default=-1, help="-1 = per-row (GPTQ paper OPT setting)")
    p.add_argument("--sym", action="store_true", help="symmetric quantization (default asymmetric)")
    p.add_argument("--seqlen", type=int, default=2048)
    p.add_argument("--nsamples-train", type=int, default=128, help="calibration + train-PPL windows")
    p.add_argument("--nsamples-eval", type=int, default=256, help="validation windows")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--eval", action="store_true", help="evaluate train/val PPL right after quantizing")
    p.add_argument("--out", default="results/quant_c4_ppl.csv", help="CSV, appended per run (with --eval)")
    p.add_argument("--output-dir", default="output", help="one sub-folder per run: checkpoint + info JSON")
    p.add_argument("--cache-dir", default=DEFAULT_ROOT)
    # From Ahmed's run_gptq_c4_big.py, for models whose activations/weights don't fit on the GPU:
    p.add_argument("--offload-acts", action="store_true",
                   help="keep calibration activations in CPU memory (saves 2 x nsamples x seqlen x hidden fp16 of VRAM)")
    p.add_argument("--sequential-eval", action="store_true",
                   help="evaluate block by block; the model never sits on the GPU as a whole")
    add_dequant_kernel_arg(p)
    p.add_argument("--profile", action="store_true",
                   help="time the parts of the quantization pipeline; prints a summary and saves profile.json "
                        "(Chrome trace, open in ui.perfetto.dev) to the run folder")
    p.add_argument("--timing-csv", default="results/quant_timing.csv",
                   help="CSV appended per quantization run with timing, VRAM/CPU memory, and profile metrics "
                        "(pass empty string to disable)")
    p.add_argument("--memory-interval", type=float, default=0.1,
                   help="VRAM/CPU memory sampling interval in seconds during quantization")


def run_dir_name(model_name, method_name, cfg, act_order=False):
    name = f"{model_name.split('/')[-1]}_{method_name.lower()}_w{cfg.bits}_g{cfg.group_size}"
    return name + ("_sym" if cfg.sym else "") + ("_act" if act_order else "")


def load_c4(tokenizer, seqlen, nsamples_train, nsamples_eval, seed, cache_dir, train=True, val=True):
    """C4 train windows (calibration set) and validation set, cached under <root>/cache."""
    train_ids = get_c4_train_eval(tokenizer, nsamples_train, seqlen, seed, cache_dir, "c4_train_opt") if train else None
    val_ids = get_c4_eval(tokenizer, seqlen, nsamples_eval, cache_dir, "c4_val_opt") if val else None
    return train_ids, val_ids


def eval_rows(model, splits, seqlen, device, base_row, sequential=False):
    """Run evaluate_ppl (or evaluate_ppl_sequential) on each (split, ids); return one CSV row per split.
    Whole-model eval moves the model to device; sequential eval leaves it on the CPU."""
    if not sequential:
        model.to(device)
    rows = []
    for split, ids in splits:
        t1 = time.time()
        ppl = (evaluate_ppl_sequential(model, ids, seqlen, device) if sequential
               else evaluate_ppl(model, ids, seqlen, device))
        rows.append(dict(base_row, split=split, nwindows=ids.numel() // seqlen,
                         ppl=round(ppl, 4), eval_seconds=round(time.time() - t1, 1)))
    return rows


def run_quantization(args, method_name, make_method, needs_calibration, act_order=False, extra_info=None,
                     csv_method_name=None):
    """Quantize every (model, bits) pair, save each run, and optionally evaluate.

    make_method(cfg) -> QuantMethod. extra_info: method options to record in the info JSON.
    csv_method_name: label for the CSV "method" column (default: method_name); the run folder and info JSON
    always use method_name.
    TODO: how about just take a QuantMethod instance as argument?
    """
    models = [resolve_model_name(m) for m in args.models]
    set_dequant_kernel(args)
    seqlen = args.seqlen
    dev = torch.device(args.device)
    torch.manual_seed(args.seed)
    timing_csv = TimingCSV(args.timing_csv) if getattr(args, "timing_csv", None) else None
    mem_interval = getattr(args, "memory_interval", 0.1)

    # OPT sizes share one tokenizer, so load it and the token tensors once.
    tokenizer = get_tokenizer(models[0], args.cache_dir)
    train_ids, val_ids = load_c4(tokenizer, seqlen, args.nsamples_train, args.nsamples_eval, args.seed,
                                 args.cache_dir, train=needs_calibration or args.eval, val=args.eval)
    calib = [(w.unsqueeze(0),) for w in train_ids.view(-1, seqlen)] if needs_calibration else None

    summary = []
    for name in models:
        for wbits in args.bits:
            if wbits == 16 and not args.eval:
                print(f"{name} w16: nothing to do without --eval, skipping")
                continue
            # Fresh FP16 weights for every bit width.
            model = get_opt(name, cache_dir=hf_cache_dir(args.cache_dir))
            model.eval()
            assert model.config.max_position_embeddings >= seqlen, (
                f"{name}: max_position_embeddings={model.config.max_position_embeddings} < {seqlen}"
            )
            model.seqlen = seqlen
            params = sum(t.numel() for t in model.parameters())

            quant_s = 0.0
            timing_row = None
            if wbits < 16:
                cfg = QuantConfig(bits=wbits, sym=args.sym, group_size=args.groupsize)
                adapter = OPTModelAdapter()
                prof = Profiler(enabled=args.profile)
                set_profiler(prof)
                # pack=True: each block's linear layers become QuantizedLinearLayerPacked4 as soon as the block is done
                # (keeps host RAM low for big models), so quant_s includes the packing
                if dev.type == "cuda":
                    with QuantizationTracker(dev, mem_interval) as tracker:
                        prof.begin_event("quantize_model")
                        quantize_model(model, adapter, make_method(cfg), calib, dev, cfg,
                                       act_device="cpu" if args.offload_acts else None, pack=True)
                        prof.end_event("quantize_model")
                    quant_s = tracker.elapsed_seconds
                    mem_metrics = tracker.metrics
                else:
                    t0 = time.perf_counter()
                    prof.begin_event("quantize_model")
                    quantize_model(model, adapter, make_method(cfg), calib, dev, cfg,
                                   act_device="cpu" if args.offload_acts else None, pack=True)
                    prof.end_event("quantize_model")
                    quant_s = time.perf_counter() - t0
                    mem_metrics = {}

                run_dir = os.path.join(args.output_dir, run_dir_name(name, method_name, cfg, act_order))
                os.makedirs(run_dir, exist_ok=True)
                ckpt = os.path.join(run_dir, "model.pt")
                torch.save(model.state_dict(), ckpt)
                info = dict(seqlen=seqlen, nsamples_train=args.nsamples_train, seed=args.seed,
                            act_order=act_order, offload_acts=args.offload_acts,
                            torch_version=torch.__version__, **(extra_info or {}), **mem_metrics)
                save_quant_info_to_json(method_name, name, cfg, ckpt, quant_s,
                                        os.path.join(run_dir, "info.json"), extra=info)
                print(f"{name} w{wbits}: quantized in {quant_s:.1f}s, saved to {run_dir}", flush=True)
                if mem_metrics:
                    for m_name in ("vram_allocated", "vram_reserved", "cpu_rss", "cpu_vms"):
                        print(f"  {m_name}: peak {mem_metrics[m_name + '_peak_gib']:.3f} GiB, "
                              f"avg {mem_metrics[m_name + '_avg_gib']:.3f} GiB", flush=True)
                prof_metrics = {}
                if args.profile:
                    prof_stats = prof.summary("name")
                    prof.print_summary()
                    prof.save(os.path.join(run_dir, "profile.json"),
                              metadata=dict(model=name, method=method_name, bits=wbits, sym=args.sym,
                                            groupsize=args.groupsize, **info))
                    print(f"profile saved to {os.path.join(run_dir, 'profile.json')}", flush=True)
                    for stage in ("calib_forward", "add_batch", "hessian_prep", "cholesky_inv",
                                  "gptq_loop", "kernel", "requant_forward", "pack"):
                        if stage in prof_stats:
                            prof_metrics[f"profile_{stage}_gpu_ms"] = round(prof_stats[stage]["gpu_total_ms"], 3)
                set_profiler(Profiler(enabled=False))

                if timing_csv is not None:
                    timing_row = {
                        "model": name,
                        "method": csv_method_name or method_name,
                        "parameters": params,
                        "dataset": "c4",
                        "wbits": wbits,
                        "nsamples": args.nsamples_train,
                        "seqlen": seqlen,
                        "seed": args.seed,
                        "groupsize": args.groupsize,
                        "percdamp": (extra_info or {}).get("percdamp", ""),
                        "sym": args.sym,
                        "act_order": act_order,
                        "offload_acts": args.offload_acts,
                        "gpu": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
                        "torch_version": torch.__version__,
                        "quantization_seconds": quant_s,
                    }
                    timing_row.update(mem_metrics)
                    timing_row.update(prof_metrics)

            if args.eval:
                base = dict(model=name, method=(csv_method_name or method_name) if wbits < 16 else "FP16", params=params,
                            wbits=wbits, sym=args.sym, groupsize=args.groupsize, act_order=act_order,
                            quant_seconds=round(quant_s, 1))
                rows = eval_rows(model, [("train", train_ids), ("val", val_ids)], seqlen, dev, base,
                                 sequential=args.sequential_eval)
                append_csv_rows(args.out, rows)
                ppls = {r["split"]: r["ppl"] for r in rows}
                eval_secs = {r["split"]: r["eval_seconds"] for r in rows}
                if timing_row is not None:
                    timing_row["train_ppl"] = ppls["train"]
                    timing_row["val_ppl"] = ppls["val"]
                    timing_row["train_eval_seconds"] = eval_secs["train"]
                    timing_row["val_eval_seconds"] = eval_secs["val"]
                summary.append((name, wbits, ppls["train"], ppls["val"]))
                print(f"{name} w{wbits}: train PPL {ppls['train']:.2f}  val PPL {ppls['val']:.2f}  "
                      f"(quant {quant_s:.0f}s)", flush=True)

            if timing_csv is not None and timing_row is not None:
                timing_csv.append(timing_row)
                print(f"timing & memory metrics appended to {args.timing_csv}", flush=True)

            del model
            gc.collect()
            torch.cuda.empty_cache()

    if summary:
        print(f"\n{'model':<24}{'wbits':>6}{'train PPL':>12}{'val PPL':>12}")
        for name, wbits, tr, va in summary:
            print(f"{name:<24}{wbits:>6}{tr:>12.2f}{va:>12.2f}")
        print(f"\nrows appended to {args.out}")
