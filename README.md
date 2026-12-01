# MyGPTQ
CUDA course project

## Time OPT quantization

Use the existing environment to measure GPTQ quantization for one OPT model:

```bash
cd gptq
source .venv/bin/activate
CUDA_VISIBLE_DEVICES=0 python opt.py facebook/opt-125m wikitext2 \
  --wbits 4 --nsamples 128 --seed 0 \
  --quantize-only --timing-csv results/opt-timing.csv
```

The script prints **GPTQ quantization time** in seconds and minutes and appends
one CSV row with the model's actual parameter count, settings, GPU, and elapsed
seconds. `--quantize-only` skips perplexity evaluation and inference benchmarking.
The existing `--benchmark` flag measures token generation, not quantization.

Memory tracking runs automatically during the same quantization interval. The
CSV adds these eight usage metrics, all in GiB (1 GiB = 1024^3 bytes):

| Memory measurement | Peak column | Average column |
| --- | --- | --- |
| CUDA tensor allocations | `vram_allocated_peak_gib` | `vram_allocated_avg_gib` |
| CUDA allocator reservations | `vram_reserved_peak_gib` | `vram_reserved_avg_gib` |
| Process resident CPU RAM (RSS) | `cpu_rss_peak_gib` | `cpu_rss_avg_gib` |
| Process virtual address space (VMS) | `cpu_vms_peak_gib` | `cpu_vms_avg_gib` |

CPU memory has no equivalent to PyTorch's CUDA allocated/reserved counters.
RSS measures resident process RAM, including the already loaded model. VMS
includes mapped files and address ranges that may have no physical RAM backing;
it is **not reserved physical RAM** and can exceed machine RAM. CPU measurements
cover this Python process, not separate workers or other programs.

The CSV also records `vram_total_gib`, `vram_free_start_gib`,
`cpu_ram_total_gib`, and `cpu_ram_available_start_gib`. These describe the selected
GPU and Linux system memory at quantization start, after model/data loading.
Available CPU RAM includes reclaimable memory. GPU free memory reflects all
processes; allocator usage metrics cover this process's PyTorch allocations.

Sampling defaults to every 100 ms; use `--memory-interval 0.05` for 50 ms.
Averages use elapsed-time-weighted trapezoidal integration of samples, including
both boundaries. CPU peaks are sampled and may miss shorter spikes. CUDA peak
counters are reset before quantization and capture peaks between samples too.
Sampling adds some overhead; use the same interval for model comparisons.
`memory_sample_interval_seconds` and `memory_sample_count` are saved as well.

On each run the CSV header gains any missing columns, preserving existing rows
and columns; older results have blank cells for uncollected metrics. Updates use
an atomic file replacement. Malformed CSVs are rejected before model loading.
Use one writer at a time for a given CSV file.

The timer covers the complete `opt_sequential` call: calibration input capture,
layer transfers, Hessian collection, GPTQ weight quantization, and propagation
through quantized layers. CUDA is synchronized before and after timing. Model
loading, dataset loading/tokenization, evaluation, and optional checkpoint
packing/saving are excluded. Calibration data loaders still prepare their usual
test data before the timer starts.

Compare different OPT sizes using the same settings and GPU (run from `gptq`):

```bash
for size in 125m 350m 1.3b 2.7b; do
  CUDA_VISIBLE_DEVICES=0 python opt.py "facebook/opt-${size}" wikitext2 \
    --wbits 4 --nsamples 128 --seed 0 \
    --quantize-only --timing-csv results/opt-timing.csv || break
done
```

Add larger sizes as your CPU RAM and GPU memory allow. Repeat the loop for
multiple measurements; each invocation loads a fresh model and appends a row.
Keep bit width, sample count, sequence length, dataset, seed, and quantization
options fixed when comparing parameter counts. These are complete quantization
run times without a separate GPU warmup pass, so first-use CUDA overhead within
quantization is included.
