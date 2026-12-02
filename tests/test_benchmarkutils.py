import csv
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from benchmarkutils import GIB, QuantizationTracker, TimingCSV  # noqa: E402


class MemoryTrackerTests(unittest.TestCase):
    def test_time_weighted_averages_and_unsampled_gpu_peaks(self):
        tracker = QuantizationTracker('cuda:0')
        tracker._sample = Mock(side_effect=[(0, 0, 100, 200), (20, 40, 300, 600)])
        with patch('benchmarkutils.torch.cuda.synchronize'), \
                patch('benchmarkutils.torch.cuda.mem_get_info', return_value=(500, 1000)), \
                patch('benchmarkutils.torch.cuda.reset_peak_memory_stats') as reset, \
                patch('benchmarkutils.torch.cuda.max_memory_allocated', return_value=99), \
                patch('benchmarkutils.torch.cuda.max_memory_reserved', return_value=199), \
                patch('benchmarkutils.system_memory', return_value=(2000, 1500)), \
                patch('benchmarkutils.threading.Thread'), \
                patch('benchmarkutils.time.perf_counter', side_effect=[0.0, 10.0]):
            with tracker:
                tracker._samples.append((2.0, (10, 20, 200, 400)))
            reset.assert_called_once_with('cuda:0')
        self.assertEqual(tracker.elapsed_seconds, 10)
        self.assertAlmostEqual(tracker.metrics['vram_allocated_avg_gib'] * GIB, 13)
        self.assertAlmostEqual(tracker.metrics['vram_reserved_avg_gib'] * GIB, 26)
        self.assertAlmostEqual(tracker.metrics['cpu_rss_avg_gib'] * GIB, 230)
        self.assertAlmostEqual(tracker.metrics['cpu_vms_avg_gib'] * GIB, 460)
        self.assertEqual(tracker.metrics['vram_allocated_peak_gib'] * GIB, 99)
        self.assertEqual(tracker.metrics['vram_reserved_peak_gib'] * GIB, 199)
        self.assertEqual(tracker.metrics['cpu_rss_peak_gib'] * GIB, 300)
        self.assertEqual(tracker.metrics['cpu_vms_peak_gib'] * GIB, 600)
        self.assertEqual(tracker.metrics['vram_total_gib'] * GIB, 1000)
        self.assertEqual(tracker.metrics['cpu_ram_available_start_gib'] * GIB, 1500)

    def test_rejects_invalid_intervals(self):
        for interval in (0, -1, float('nan'), float('inf')):
            with self.subTest(interval=interval), self.assertRaises(ValueError):
                QuantizationTracker('cuda:0', interval)


class TimingCSVTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.path = Path(self.folder.name) / 'results.csv'

    def test_adds_memory_columns_preserving_historical_values_and_custom_columns(self):
        self.path.write_bytes(b'model,quantization_seconds,note\r\nold-opt,3600,"keep, me"\r\n')
        csv_file = TimingCSV(self.path)
        csv_file.append({'model': 'new-opt', 'quantization_seconds': 100, 'cpu_rss_peak_gib': 2})
        csv_file.append({'model': 'third-opt', 'quantization_seconds': 200, 'cpu_rss_peak_gib': 3})
        with self.path.open(newline='') as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0]['note'], 'keep, me')
        self.assertEqual(rows[0]['quantization_seconds'], '3600')
        self.assertEqual(rows[0]['cpu_rss_peak_gib'], '')
        self.assertEqual(rows[1]['quantization_seconds'], '100')
        self.assertEqual(rows[2]['cpu_rss_peak_gib'], '3')

    def test_failure_preserves_original_file(self):
        csv_file = TimingCSV(self.path)
        csv_file.append({'model': 'old-opt', 'quantization_seconds': 3600})
        original = self.path.read_bytes()
        with patch('benchmarkutils.os.replace', side_effect=OSError('simulated failure')):
            with self.assertRaises(OSError):
                csv_file.append({'model': 'new-opt', 'cpu_rss_peak_gib': 2})
        self.assertEqual(self.path.read_bytes(), original)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_rejects_malformed_csv_without_modification(self):
        for content in ('model,time\nopt,1,extra\n', 'model,model\nopt,opt\n'):
            self.path.write_text(content)
            with self.assertRaises(ValueError):
                TimingCSV(self.path)
            self.assertEqual(self.path.read_text(), content)


if __name__ == '__main__':
    unittest.main()
