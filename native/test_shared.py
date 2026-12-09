import math
import unittest

from shared import (
    duplicated_shared_update,
    initialize_shared,
    reference_shared_step,
    shared_layout,
    train_shared_step,
)
from training import samples


# Exact hand oracle for d=h=1 with layout [S, b, T, r, w0, w1, q].
# All tanh pre-activations are 0 (derivative 1); the two shared uses still see
# nonzero local inputs (raw x=3/5 at position 0; adapted x1=r=3 at position 1),
# so the two site contributions are exact and differ for S (16 vs 12).
HAND_P = {'inputs': 1, 'hidden': 1, 'values': [0., 0., 0., 3., 2., 2., 1.]}
HAND_DATA = [(0, [3.], 0.), (1, [5.], 0.)]
HAND_POS0 = [16., 4., 0., 0., 0., 0., 0.]
HAND_POS1 = [12., 4., 0., 0., 0., 0., 0.]
HAND_GRAD = [28., 8., 0., 0., 0., 0., 2.]
HAND_PARAMS = [-7., -2., 0., 3., 2., 2., .5]


class SharedTwoPositionTests(unittest.TestCase):
    def test_hand_calculated_two_position_contributions_and_single_update(self):
        result = train_shared_step(HAND_P, HAND_DATA, microbatch=1, lr=.25)
        self.assertEqual(result['loss'], 1.)
        self.assertEqual(result['outputs'], [1., 1.])
        self.assertEqual(result['sample_ids'], [0, 1])
        self.assertEqual(result['outputs_by_id'], {0: 1., 1: 1.})
        self.assertEqual(result['microbatches'], [[0], [1]])
        # Acceptance: the two usage positions are checked separately, not only
        # through the final loss.
        self.assertEqual(result['position_gradients'][0], HAND_POS0)
        self.assertEqual(result['position_gradients'][1], HAND_POS1)
        self.assertEqual(result['gradients'], HAND_GRAD)
        self.assertEqual(result['parameters'], HAND_PARAMS)
        # Site splits recombine into the single accumulated gradient.
        for i, (g0, g1, g) in enumerate(zip(*result['position_gradients'],
                                          result['gradients'])):
            if i in (0, 1):  # shared S, b slots
                self.assertEqual(g0 + g1, g)
        self.assertEqual(result['shared_contributions']['S'],
                         [[16.], [12.]])
        self.assertEqual(result['shared_contributions']['b'], [[4.], [4.]])
        # The caller's parameter state is never mutated by the pure step.
        self.assertEqual(HAND_P['values'], [0., 0., 0., 3., 2., 2., 1.])

    def test_both_positions_read_one_version_with_one_fingerprint(self):
        result = train_shared_step(HAND_P, HAND_DATA, microbatch=1, lr=.25)
        versions = {e['parameter_version'] for e in result['events']}
        fingerprints = {e['parameter_fingerprint'] for e in result['events']}
        self.assertEqual(versions, {0})
        self.assertEqual(len(fingerprints), 1)
        fp = result['parameter_fingerprint']
        self.assertEqual(result['parameter_version'], 0)
        self.assertEqual(
            [(r['position'], r['parameter_version'], r['parameter_fingerprint'])
             for r in result['parameter_reads']],
            [(0, 0, fp), (1, 0, fp)])
        # Every chunk traces both forward reads before/around the backwards.
        by_chunk = {}
        for e in result['events']:
            by_chunk.setdefault(e['microbatch'], []).append(
                (e['position'], e['phase']))
        for chunk_events in by_chunk.values():
            self.assertIn((0, 'forward'), chunk_events)
            self.assertIn((1, 'forward'), chunk_events)
            self.assertIn((1, 'backward'), chunk_events)
            self.assertIn((0, 'backward'), chunk_events)
        # Version labels are identical even when microbatch=1 splits the two
        # samples into separate chunks (the strongest partition case).
        for e in result['events']:
            self.assertEqual(e['parameter_version'],
                             result['parameter_reads'][0]['parameter_version'])

    def test_naive_two_copies_diverge_but_tied_update_stays_consistent(self):
        audit = duplicated_shared_update(HAND_P, HAND_DATA, microbatch=1, lr=.25)
        # The naive representation updates the two use sites as separate state.
        self.assertEqual(audit['copy_gradients'][0], [16., 4.])
        self.assertEqual(audit['copy_gradients'][1], [12., 4.])
        self.assertEqual(audit['updated_copies'][0], [-4., -1.])
        self.assertEqual(audit['updated_copies'][1], [-3., -1.])
        self.assertTrue(audit['copies_diverge'])
        self.assertEqual(audit['max_copy_abs_diff'], 1.)
        # The tied kernel applies the summed contribution exactly once:
        # S: 0 - .25*(16+12) = -7 ; b: 0 - .25*(4+4) = -2.
        self.assertEqual(audit['tied_updated_shared'], [-7., -2.])
        tied = train_shared_step(HAND_P, HAND_DATA, 1, .25)
        self.assertEqual(tied['parameters'][0:2], [-7., -2.])

    def test_microbatch_partitions_match_independent_whole_batch_reference(self):
        p = initialize_shared(3, 5, 7)
        data = samples(11, 3, 9)
        expected = reference_shared_step(p, data, .03)
        for size in (1, 2, 3, 7, 11, 20):
            actual = train_shared_step(p, data, size, .03)
            self.assertEqual(actual['sample_ids'], list(range(11)))
            self.assertEqual([sid for chunk in actual['microbatches']
                              for sid in chunk], list(range(11)))
            self.assertAlmostEqual(actual['loss'], expected['loss'], places=13)
            for key in ('outputs', 'gradients', 'parameters'):
                for got, want in zip(actual[key], expected[key]):
                    self.assertAlmostEqual(got, want, places=12, msg=key)
            for site in range(2):
                for got, want in zip(actual['position_gradients'][site],
                                      expected['position_gradients'][site]):
                    self.assertAlmostEqual(got, want, places=12,
                                           msg=f'position {site}')
            # Identity-keyed outputs survive any partition.
            for sid, pred in expected['outputs_by_id'].items():
                self.assertAlmostEqual(actual['outputs_by_id'][sid], pred,
                                       places=12)

    def test_reordered_samples_are_identity_stable_and_gradient_invariant(self):
        p = initialize_shared(4, 6, 11)
        data = samples(17, 4, 23)
        original = train_shared_step(p, data, 4, .03)
        reversed_run = train_shared_step(p, list(reversed(data)), 3, .03)
        shuffled = data.copy()
        import random
        random.Random(20261209).shuffle(shuffled)
        shuffled_run = train_shared_step(p, shuffled, 5, .03)
        for run in (reversed_run, shuffled_run):
            # Outputs return by input identity regardless of submission order.
            self.assertEqual(set(run['outputs_by_id']), set(original['outputs_by_id']))
            for sid, pred in original['outputs_by_id'].items():
                self.assertAlmostEqual(run['outputs_by_id'][sid], pred, places=12)
            for got, want in zip(run['gradients'], original['gradients']):
                self.assertAlmostEqual(got, want, places=12)
            for got, want in zip(run['parameters'], original['parameters']):
                self.assertAlmostEqual(got, want, places=12)
            for site in range(2):
                for got, want in zip(run['position_gradients'][site],
                                      original['position_gradients'][site]):
                    self.assertAlmostEqual(got, want, places=12)
        # Original-order output list always follows the supplied identity order.
        self.assertEqual(reversed_run['sample_ids'], list(range(16, -1, -1)))

    def test_total_gradient_passes_central_difference_check(self):
        p = initialize_shared(2, 3, 2)
        data = samples(5, 2, 1)
        gradient = train_shared_step(p, data, 3, 0)['gradients']
        for i in range(shared_layout(2, 3)['total']):
            plus = {'inputs': 2, 'hidden': 3, 'values': p['values'].copy()}
            minus = {'inputs': 2, 'hidden': 3, 'values': p['values'].copy()}
            plus['values'][i] += 1e-6
            minus['values'][i] -= 1e-6
            numeric = ((reference_shared_step(plus, data, 0)['loss']
                        - reference_shared_step(minus, data, 0)['loss']) / 2e-6)
            self.assertAlmostEqual(gradient[i], numeric, places=8,
                                   msg=f'parameter {i}')

    def test_per_position_contributions_match_isolated_copy_gradients(self):
        # The site decomposition must equal what two independent forward
        # copies (one per use site) would receive from the same snapshot.
        p = initialize_shared(3, 4, 13)
        data = samples(9, 3, 5)
        result = train_shared_step(p, data, 2, .03)
        audit = duplicated_shared_update(p, data, 2, .03)
        layout = shared_layout(3, 4)
        s0, s1 = layout['S']
        b0, b1 = layout['b']
        for site in range(2):
            site_flat = result['position_gradients'][site]
            expected_shared = site_flat[s0:s1] + site_flat[b0:b1]
            self.assertEqual(expected_shared, audit['copy_gradients'][site])
        # Sum of site contributions is exactly the shared part of the gradient.
        for index in list(range(s0, s1)) + list(range(b0, b1)):
            self.assertAlmostEqual(
                result['gradients'][index],
                result['position_gradients'][0][index]
                + result['position_gradients'][1][index], places=13)

    def test_twenty_updates_track_whole_batch_reference(self):
        p = initialize_shared(3, 5, 7)
        data = samples(17, 3, 9)
        tied = p
        reference = initialize_shared(3, 5, 7)
        for _ in range(20):
            actual = train_shared_step(tied, data, 4, .03)
            expected = reference_shared_step(reference, data, .03)
            for got, want in zip(actual['parameters'], expected['parameters']):
                self.assertAlmostEqual(got, want, places=12)
            tied = {'inputs': 3, 'hidden': 5, 'values': actual['parameters']}
            reference = {'inputs': 3, 'hidden': 5, 'values': expected['parameters']}

    def test_original_parameter_state_is_preserved(self):
        p = initialize_shared(2, 3, 1)
        snapshot = p['values'].copy()
        train_shared_step(p, samples(4, 2, 1), 2, .03)
        self.assertEqual(p['values'], snapshot)

    def test_invalid_inputs_raise_before_or_during_training(self):
        p = initialize_shared(2, 3, 1)
        data = samples(2, 2, 1)
        for size in (0, -1, 1.5):
            with self.assertRaises(ValueError):
                train_shared_step(p, data, size)
        for bad_data in ([], data + data, [(0, [1], 0)],
                          [(0, [float('nan'), 0], 0)],
                          [(0, [1.0, float('inf')], 0)]):
            with self.assertRaises(ValueError):
                train_shared_step(p, bad_data, 1, .01)
        with self.assertRaises(ValueError):
            train_shared_step(p, data, 1, float('nan'))
        with self.assertRaises(ValueError):
            train_shared_step(p, data, 1, -0.1)
        bad_p = {'inputs': 2, 'hidden': 3,
                 'values': p['values'][:-1]}  # wrong layout length
        with self.assertRaises(ValueError):
            train_shared_step(bad_p, data, 1, .01)
        with self.assertRaises(ValueError):
            initialize_shared(0, 3, 1)

    def test_overflow_is_rejected_not_returned(self):
        # q=1e308 makes predictions and the MSE/gradient overflow to inf.
        p = {'inputs': 1, 'hidden': 1,
             'values': [0., 0., 0., 0., 0., 0., 1e308]}
        with self.assertRaises((ValueError, OverflowError)):
            train_shared_step(p, [(0, [1.], 0.)], 1, .01)
        with self.assertRaises((ValueError, OverflowError)):
            reference_shared_step(p, [(0, [1.], 0.)], .01)


if __name__ == '__main__':
    unittest.main()
