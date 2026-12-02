"""CUDA/CPU memory sampling and schema-safe timing CSV utilities.

Ported from expr/test-original-deployment-local (gptq/benchmarkutils.py) so
MyGPTQ runs produce the same VRAM/CPU memory metrics as opt-timing.csv.
"""
import csv
import os
from pathlib import Path
import tempfile
import threading
import time

import torch


GIB = 1024 ** 3


def cpu_memory():
    """Return this process's resident and virtual memory in bytes on Linux."""
    pages = Path('/proc/self/statm').read_text().split()
    page_size = os.sysconf('SC_PAGE_SIZE')
    return int(pages[1]) * page_size, int(pages[0]) * page_size


def system_memory():
    values = {}
    for line in Path('/proc/meminfo').read_text().splitlines():
        name, value = line.split(':', 1)
        values[name] = int(value.split()[0]) * 1024
    return values['MemTotal'], values['MemAvailable']


class QuantizationTracker:
    """Time a synchronized CUDA interval and sample process memory within it."""

    def __init__(self, device, interval=0.1):
        if not 0 < interval < float('inf'):
            raise ValueError('Memory sampling interval must be finite and positive.')
        self.device = device
        self.interval = interval
        self._stop = threading.Event()
        self._samples = []
        self._error = None

    def _sample(self):
        stats = torch.cuda.memory_stats(self.device)
        rss, vms = cpu_memory()
        return (stats.get('allocated_bytes.all.current', 0),
                stats.get('reserved_bytes.all.current', 0), rss, vms)

    def _monitor(self):
        try:
            while not self._stop.wait(self.interval):
                values = self._sample()
                self._samples.append((time.perf_counter(), values))
        except Exception as exc:
            self._error = exc

    def __enter__(self):
        torch.cuda.synchronize(self.device)
        free, total = torch.cuda.mem_get_info(self.device)
        ram_total, ram_available = system_memory()
        self.metrics = {
            'vram_total_gib': total / GIB,
            'vram_free_start_gib': free / GIB,
            'cpu_ram_total_gib': ram_total / GIB,
            'cpu_ram_available_start_gib': ram_available / GIB,
        }
        torch.cuda.reset_peak_memory_stats(self.device)
        initial = self._sample()
        self._thread = threading.Thread(target=self._monitor, daemon=True)
        self._started = time.perf_counter()
        self._samples.append((self._started, initial))
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            torch.cuda.synchronize(self.device)
        finally:
            finished = time.perf_counter()
            self.elapsed_seconds = finished - self._started
            self._stop.set()
            self._thread.join()
        if exc_type is not None:
            return False
        if self._error is not None:
            raise RuntimeError('Memory sampling failed') from self._error

        samples = [(t, values) for t, values in self._samples if t < finished]
        samples.append((finished, self._sample()))
        averages = [0.0] * 4
        for (t0, previous), (t1, current) in zip(samples, samples[1:]):
            for i in range(4):
                averages[i] += (previous[i] + current[i]) * 0.5 * (t1 - t0)
        if self.elapsed_seconds > 0:
            averages = [value / self.elapsed_seconds for value in averages]
        else:
            averages = [float(samples[-1][1][i]) for i in range(4)]
        peaks = [max(values[i] for _, values in samples) for i in range(4)]
        # Allocator counters also catch GPU spikes between periodic samples.
        peaks[0] = max(peaks[0], torch.cuda.max_memory_allocated(self.device))
        peaks[1] = max(peaks[1], torch.cuda.max_memory_reserved(self.device))
        for name, peak, average in zip(
            ('vram_allocated', 'vram_reserved', 'cpu_rss', 'cpu_vms'), peaks, averages
        ):
            self.metrics[name + '_peak_gib'] = peak / GIB
            self.metrics[name + '_avg_gib'] = average / GIB
        self.metrics['memory_sample_interval_seconds'] = self.interval
        self.metrics['memory_sample_count'] = len(samples)
        return False


class TimingCSV:
    """Add run columns without discarding or misaligning historical results."""

    def __init__(self, path):
        self.path = Path(path)
        self._read()  # Validate before loading an expensive model.

    def _read(self):
        if not self.path.exists() or not self.path.stat().st_size:
            return [], []
        with self.path.open(newline='') as handle:
            reader = csv.DictReader(handle)
            fields = reader.fieldnames
            if not fields or len(set(fields)) != len(fields) or any(not f for f in fields):
                raise ValueError('Invalid CSV header: %s' % self.path)
            rows = list(reader)
            if any(None in row for row in rows):
                raise ValueError('CSV row has more values than header columns: %s' % self.path)
        return fields, rows

    def append(self, row):
        fields, rows = self._read()
        fields.extend(field for field in row if field not in fields)
        rows.append(row)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode='w', newline='', dir=self.path.parent,
                prefix=self.path.name + '.', suffix='.tmp', delete=False,
            ) as handle:
                temp_path = Path(handle.name)
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_path, self.path)
        finally:
            if temp_path is not None and temp_path.exists():
                temp_path.unlink()
