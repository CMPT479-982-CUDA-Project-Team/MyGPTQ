"""Lightweight profiler for timing parts of the quantization pipeline.

Usage:
    prof = Profiler()
    prof.begin_event("hessian")
    ...                                   # some work
    prof.end_event("hessian")
    with prof.event("cholesky"):          # same thing as a context manager
        ...
    prof.print_summary()
    prof.save("results/profile.json")

Each event records two times:
  - gpu_ms: device time between two CUDA events on the current stream. It doesn't sync at begin/end, so it
    doesn't change how the pipeline runs. It includes any idle time on the stream between the two points.
  - cpu_ms: host wall-clock time. If the region has no sync, this is only the time spent launching kernels.
Events can be nested. Each event also becomes an NVTX range, so the same names show up in Nsight Systems
(`nsys profile -t cuda,nvtx python ...`).

save() writes a Chrome trace JSON file (open it in https://ui.perfetto.dev or chrome://tracing) with a CPU track
and a GPU track. The file also has a "summary" key with per-name totals (count / total / mean / min / max).

To profile code deep in the pipeline without passing the profiler around, set a global one with
set_profiler(Profiler()) and call get_profiler() where the events are. The default global profiler is
disabled, so begin_event/end_event do nothing.
"""
import json
import os
import time
from contextlib import contextmanager

import torch


class Profiler:
    def __init__(self, enabled=True, use_cuda=None, nvtx=True):
        self.enabled = enabled
        self.use_cuda = torch.cuda.is_available() if use_cuda is None else use_cuda
        self.nvtx = nvtx and self.use_cuda
        self.stack = []   # open events: (name, cpu_start, gpu_start_event)
        self.events = []  # closed events: dicts, gpu times filled in later by _resolve_gpu_times()
        self.gpu_origin = None
        if self.enabled and self.use_cuda:
            self.gpu_origin = torch.cuda.Event(enable_timing=True)
            self.gpu_origin.record()
            # wait until the origin event has run on the GPU (this may also initialize CUDA), then read the CPU
            # clock, so both tracks start at the same moment
            torch.cuda.synchronize()
        self.cpu_origin = time.perf_counter()

    def begin_event(self, name):
        if not self.enabled:
            return
        if self.nvtx:
            torch.cuda.nvtx.range_push(name)
        gpu_start = None
        if self.use_cuda:
            gpu_start = torch.cuda.Event(enable_timing=True)
            gpu_start.record()
        self.stack.append((name, time.perf_counter(), gpu_start))

    def end_event(self, name):
        if not self.enabled:
            return
        cpu_end = time.perf_counter()
        gpu_end = None
        if self.use_cuda:
            gpu_end = torch.cuda.Event(enable_timing=True)
            gpu_end.record()
        if self.nvtx:
            torch.cuda.nvtx.range_pop()
        if not self.stack or self.stack[-1][0] != name:
            open_name = self.stack[-1][0] if self.stack else None
            raise RuntimeError(f"end_event('{name}') does not match the innermost open event '{open_name}'")
        _, cpu_start, gpu_start = self.stack.pop()
        self.events.append(dict(
            name=name,
            path="/".join([e[0] for e in self.stack] + [name]),
            depth=len(self.stack),
            cpu_start_ms=(cpu_start - self.cpu_origin) * 1e3,
            cpu_end_ms=(cpu_end - self.cpu_origin) * 1e3,
            cpu_ms=(cpu_end - cpu_start) * 1e3,
            gpu_start_event=gpu_start,
            gpu_end_event=gpu_end,
        ))

    @contextmanager
    def event(self, name):
        self.begin_event(name)
        try:
            yield
        finally:
            self.end_event(name)

    def _resolve_gpu_times(self):
        """Turn the recorded CUDA event pairs into gpu_start_ms / gpu_ms. Waits for the GPU once."""
        if not self.use_cuda:
            return
        torch.cuda.synchronize()
        for e in self.events:
            if e["gpu_start_event"] is None:
                continue
            # elapsed_time() is a float32 in ms (~2 us resolution at 30 s). Measure both trace ends from the origin
            # so rounding keeps their order and nested slices stay nested; gpu_ms is measured directly (more precise).
            e["gpu_start_ms"] = self.gpu_origin.elapsed_time(e["gpu_start_event"])
            e["gpu_end_ms"] = self.gpu_origin.elapsed_time(e["gpu_end_event"])
            e["gpu_ms"] = e["gpu_start_event"].elapsed_time(e["gpu_end_event"])
            e["gpu_start_event"] = e["gpu_end_event"] = None  # don't keep many CUDA events alive

    def summary(self, key="name"):
        """Per-event totals, grouped by key ("name", or "path" to keep different nestings apart)."""
        self._resolve_gpu_times()
        stats = {}
        for e in self.events:
            s = stats.setdefault(e[key], dict(count=0, cpu_total_ms=0.0, gpu_total_ms=0.0,
                                              gpu_min_ms=float("inf"), gpu_max_ms=0.0))
            s["count"] += 1
            s["cpu_total_ms"] += e["cpu_ms"]
            if "gpu_ms" in e:
                s["gpu_total_ms"] += e["gpu_ms"]
                s["gpu_min_ms"] = min(s["gpu_min_ms"], e["gpu_ms"])
                s["gpu_max_ms"] = max(s["gpu_max_ms"], e["gpu_ms"])
        for s in stats.values():
            s["cpu_mean_ms"] = s["cpu_total_ms"] / s["count"]
            s["gpu_mean_ms"] = s["gpu_total_ms"] / s["count"]
            if s["gpu_min_ms"] == float("inf"):
                s["gpu_min_ms"] = 0.0
        return stats

    def print_summary(self, key="name"):
        stats = self.summary(key)
        print(f"{key:<40}{'count':>8}{'gpu total ms':>14}{'gpu mean ms':>13}{'cpu total ms':>14}")
        for name, s in sorted(stats.items(), key=lambda kv: -kv[1]["gpu_total_ms"]):
            print(f"{name:<40}{s['count']:>8}{s['gpu_total_ms']:>14.3f}{s['gpu_mean_ms']:>13.3f}"
                  f"{s['cpu_total_ms']:>14.3f}")

    def save(self, path, metadata=None):
        """Write a Chrome trace JSON file (with CPU and GPU tracks) plus the per-name summary."""
        if self.stack:
            raise RuntimeError(f"cannot save with open events: {[e[0] for e in self.stack]}")
        stats = self.summary("name")
        trace = []

        def add_slice(name, tid, start_ms, end_ms, args):
            # Whole microseconds: the viewer turns ts and dur into ns separately, so fractional values can make
            # a slice overlap the next one by 1 ns (an import error). Rounding the ends keeps touching slices
            # touching. The precise times are in args.
            start_us, end_us = round(start_ms * 1e3), round(end_ms * 1e3)
            trace.append(dict(name=name, ph="X", pid=0, tid=tid, ts=start_us, dur=end_us - start_us, args=args))

        for e in self.events:
            args = dict(path=e["path"], cpu_ms=e["cpu_ms"], gpu_ms=e.get("gpu_ms"))
            add_slice(e["name"], "cpu", e["cpu_start_ms"], e["cpu_end_ms"], args)
            if "gpu_ms" in e:
                add_slice(e["name"], "gpu", e["gpu_start_ms"], e["gpu_end_ms"], args)
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as f:
            json.dump(dict(traceEvents=trace, displayTimeUnit="ms", summary=stats, metadata=metadata or {}), f,
                      indent=1)

    def reset(self):
        """Drop all recorded events (e.g. after a warm-up run)."""
        self.__init__(self.enabled, self.use_cuda, self.nvtx)


_global_profiler = Profiler(enabled=False)


def get_profiler() -> Profiler:
    return _global_profiler


def set_profiler(profiler: Profiler):
    global _global_profiler
    _global_profiler = profiler
