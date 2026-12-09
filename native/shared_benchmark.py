"""Measure shared two-position reuse training and audit its invariants.

The report records, on identical inputs and parameters:

* repeated wall-clock and per-run tracemalloc peaks for the tied kernel and
  for the independent whole-batch reference;
* a microbatch-size x sample-order sweep with per-variant reference errors and
  actual traced allocation peaks (partition/order occupancy evidence);
* max-abs errors for outputs (identity-keyed), total gradients, updated
  parameters and the two separate position contributions;
* parameter-version/fingerprint consistency of both read sites;
* an exact hand-calculated oracle plus the naive two-copy divergence.

Standard library only; no numpy/GPU.  Timings and memory tracing are separate
runs, matching native/pipeline_benchmark.py.
"""
import argparse
import hashlib
import json
import math
import platform
import random
import statistics
import time
import tracemalloc
from pathlib import Path

from shared import (
    duplicated_shared_update,
    initialize_shared,
    reference_shared_step,
    shared_layout,
    train_shared_step,
)
from training import samples


HAND_P = {'inputs': 1, 'hidden': 1, 'values': [0., 0., 0., 3., 2., 2., 1.]}
HAND_DATA = [(0, [3.], 0.), (1, [5.], 0.)]
HAND_EXPECTED = {
    'loss': 1.0,
    'outputs': [1.0, 1.0],
    'position_gradients': [
        [16., 4., 0., 0., 0., 0., 0.],
        [12., 4., 0., 0., 0., 0., 0.],
    ],
    'gradients': [28., 8., 0., 0., 0., 0., 2.],
    'parameters': [-7., -2., 0., 3., 2., 2., 0.5],
}


def measure(run, repeat):
    run()  # warm-up
    times = []
    for _ in range(repeat):
        start = time.perf_counter_ns()
        result = run()
        times.append((time.perf_counter_ns() - start) / 1e6)
    peaks = []
    for _ in range(repeat):
        tracemalloc.start()
        run()
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peaks.append(peak)
    return result, {
        'wall_ms': times,
        'median_wall_ms': statistics.median(times),
        'python_traced_peak_samples_bytes': peaks,
        'python_traced_peak_bytes': max(peaks),
        'memory_scope': ('Python allocations of one train_shared_step including '
                         'returned trace and site splits; excludes interpreter, '
                         'input and initial parameters; separately measured from wall clock'),
    }


def max_abs(a, b):
    return max(abs(x - y) for x, y in zip(a, b))


def traced_peak(run):
    tracemalloc.start()
    run()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak


def build_hand_check():
    actual = train_shared_step(HAND_P, HAND_DATA, microbatch=1, lr=.25)
    exact = {
        key: actual[key] == expected
        for key, expected in HAND_EXPECTED.items()
    }
    duplicate = duplicated_shared_update(HAND_P, HAND_DATA, 1, .25)
    return {
        'description': ('d=h=1 exact tanh(0) oracle; position 0 sees raw x=3/5, '
                        'position 1 sees adapted x1=3; lr=0.25, global n=2'),
        'expected': HAND_EXPECTED,
        'actual': {key: actual[key] for key in HAND_EXPECTED},
        'exact_match': all(exact.values()),
        'field_exact_match': exact,
        'naive_duplicate': {
            'updated_copy_position_0_shared': duplicate['updated_copies'][0],
            'updated_copy_position_1_shared': duplicate['updated_copies'][1],
            'tied_single_update_shared': duplicate['tied_updated_shared'],
            'max_copy_abs_diff': duplicate['max_copy_abs_diff'],
            'copies_diverge': duplicate['copies_diverge'],
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--samples', type=int, default=129)
    parser.add_argument('--microbatch', type=int, default=16)
    parser.add_argument('--repeat', type=int, default=7)
    parser.add_argument('--output', default='public/shared-benchmark.json')
    args = parser.parse_args()
    if args.samples <= 0 or args.microbatch <= 0 or args.repeat < 3:
        parser.error('positive samples and microbatch, at least three repetitions required')

    p = initialize_shared()
    data = samples(args.samples, p['inputs'], 19)
    result, measurement = measure(
        lambda: train_shared_step(p, data, args.microbatch), args.repeat)
    reference, reference_measurement = measure(
        lambda: reference_shared_step(p, data), args.repeat)

    errors = {
        'outputs': max_abs(result['outputs'], reference['outputs']),
        'gradients': max_abs(result['gradients'], reference['gradients']),
        'parameters': max_abs(result['parameters'], reference['parameters']),
        'position_gradients': max(
            max_abs(result['position_gradients'][site],
                    reference['position_gradients'][site])
            for site in range(2)),
    }
    loss_error = abs(result['loss'] - reference['loss'])
    finite_values = [*errors.values(), loss_error]
    if not all(math.isfinite(v) for v in finite_values) or max(errors.values()) > 1e-12 \
            or loss_error > 1e-12:
        raise RuntimeError(f'shared reference mismatch: {errors} loss={loss_error}')

    # Partition x order sweep: numerical parity plus real traced occupancy.
    shuffled = data.copy()
    random.Random(20261209).shuffle(shuffled)
    orderings = [('original', data), ('reversed', list(reversed(data))),
                 ('shuffled-seed-20261209', shuffled)]
    sizes = sorted({1, 3, args.microbatch, 64, args.samples})
    sweep = []
    sweep_max_error = 0.0
    for order_name, ordered in orderings:
        order_reference = reference_shared_step(p, ordered)
        for size in sizes:
            variant = train_shared_step(p, ordered, size)
            peak = traced_peak(lambda: train_shared_step(p, ordered, size))
            output_id_error = max(
                abs(variant['outputs_by_id'][sid] - result['outputs_by_id'][sid])
                for sid in result['sample_ids'])
            variant_errors = {
                'outputs_by_identity': output_id_error,
                'gradients': max_abs(variant['gradients'], reference['gradients']),
                'parameters': max_abs(variant['parameters'], reference['parameters']),
                'position_gradients': max(
                    max_abs(variant['position_gradients'][site],
                            reference['position_gradients'][site])
                    for site in range(2)),
                'loss': abs(variant['loss'] - reference['loss']),
            }
            sweep_max_error = max(sweep_max_error,
                                  max(variant_errors.values()))
            sweep.append({
                'order': order_name,
                'microbatch': size,
                'chunks': len(variant['microbatches']),
                'event_count': len(variant['events']),
                'python_traced_peak_bytes': peak,
                'max_abs_error_vs_whole_batch': variant_errors,
            })
    if sweep_max_error > 1e-12:
        raise RuntimeError(f'partition/order sweep mismatch: {sweep_max_error}')

    versions = {event['parameter_version'] for event in result['events']}
    fingerprints = {event['parameter_fingerprint'] for event in result['events']}
    version_consistency = {
        'event_parameter_versions': sorted(versions),
        'event_fingerprint_count': len(fingerprints),
        'read_records': result['parameter_reads'],
        'both_positions_same_version': (
            versions == {0}
            and len(fingerprints) == 1
            and all(read['parameter_version'] == result['parameter_version']
                    and read['parameter_fingerprint'] == result['parameter_fingerprint']
                    for read in result['parameter_reads'])),
    }

    hand_check = build_hand_check()
    if not hand_check['exact_match'] or not hand_check['naive_duplicate']['copies_diverge']:
        raise RuntimeError('hand oracle or naive-divergence check failed')

    source = {
        name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        for name in ('shared.py', 'shared_benchmark.py', 'training.py')
    }
    report = {
        'schema': 1,
        'engine': ('Python standard library CPU float64, tied two-position tanh '
                   'reuse (shared S,b read at two positions per prediction); '
                   'single process, microbatched, one synchronous SGD update'),
        'environment': {'python': platform.python_version(),
                        'platform': platform.platform(),
                        'machine': platform.machine()},
        'workload': {'samples': args.samples, 'microbatch': args.microbatch,
                     'inputs': p['inputs'], 'hidden': p['hidden'],
                     'parameter_count': len(p['values']),
                     'shared_parameter_count': shared_layout(
                         p['inputs'], p['hidden'])['shared_count'],
                     'model': 'S,b shared by position0 (raw x) and position1 (adapter x1=r+T a0); unique adapter T,r and heads w0,w1,q',
                     'seed_parameters': 7, 'seed_samples': 19,
                     'order_shuffle_seed': 20261209, 'learning_rate': .03},
        'measurement': measurement,
        'whole_batch_reference_measurement': reference_measurement,
        'partition_order_sweep': sweep,
        'partition_order_sweep_max_abs_error': sweep_max_error,
        'reference_max_abs_error': errors,
        'reference_loss_abs_error': loss_error,
        'version_consistency': version_consistency,
        'hand_oracle': hand_check,
        'source_sha256': source,
        'result': result,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    summary = {k: v for k, v in report.items()
               if k not in ('result', 'partition_order_sweep', 'hand_oracle',
                            'version_consistency', 'measurement',
                            'whole_batch_reference_measurement')}
    summary['measurement'] = {'median_wall_ms': measurement['median_wall_ms'],
                              'python_traced_peak_bytes': measurement['python_traced_peak_bytes']}
    summary['whole_batch_reference_measurement'] = {
        'median_wall_ms': reference_measurement['median_wall_ms'],
        'python_traced_peak_bytes': reference_measurement['python_traced_peak_bytes']}
    summary['version_consistent'] = version_consistency['both_positions_same_version']
    summary['hand_oracle_exact_match'] = hand_check['exact_match']
    summary['sweep_variants'] = len(sweep)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
