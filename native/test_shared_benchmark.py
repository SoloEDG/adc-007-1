import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class SharedBenchmarkTests(unittest.TestCase):
    def test_report_binds_site_contributions_version_and_sweep(self):
        # Missing per-position decomposition, version check or partition sweep
        # would leave the feature's acceptance criteria unverified.
        script = Path(__file__).with_name('shared_benchmark.py')
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / 'shared.json'
            run = subprocess.run([
                sys.executable, str(script), '--samples', '11', '--microbatch', '3',
                '--repeat', '3', '--output', str(output),
            ], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            report = json.loads(output.read_text())
        self.assertEqual(report['workload']['samples'], 11)
        self.assertEqual(report['workload']['microbatch'], 3)
        self.assertEqual(report['workload']['shared_parameter_count'], 108)
        self.assertEqual(len(report['measurement']['wall_ms']), 3)
        self.assertGreater(report['measurement']['python_traced_peak_bytes'], 0)
        self.assertLessEqual(max(report['reference_max_abs_error'].values()), 1e-12)
        self.assertLessEqual(report['partition_order_sweep_max_abs_error'], 1e-12)
        # Both usage positions share one version label and one fingerprint.
        self.assertTrue(report['version_consistency']['both_positions_same_version'])
        self.assertEqual(
            {event['parameter_version'] for event in report['result']['events']}, {0})
        self.assertEqual(
            {event['parameter_fingerprint'] for event in report['result']['events']},
            {report['result']['parameter_fingerprint']})
        # Exact hand oracle and the naive two-copy divergence are recorded.
        self.assertTrue(report['hand_oracle']['exact_match'])
        self.assertGreater(
            report['hand_oracle']['naive_duplicate']['max_copy_abs_diff'], 0.0)
        orders = {variant['order'] for variant in report['partition_order_sweep']}
        self.assertIn('reversed', orders)
        self.assertIn('shuffled-seed-20261209', orders)
        self.assertTrue(all(
            variant['python_traced_peak_bytes'] > 0
            for variant in report['partition_order_sweep']))
        self.assertIn('shared.py', report['source_sha256'])
        self.assertIn('training.py', report['source_sha256'])


if __name__ == '__main__':
    unittest.main()
