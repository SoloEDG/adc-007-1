"""Shared-parameter two-position reuse training, CPU float64, stdlib only.

The two-stage chain in ``training.py`` / ``pipeline.py`` gives every parameter
group exactly one forward use per prediction.  This entry models the case where
the *same* parameter state is read at two positions inside one prediction:

    a0 = tanh(S x + b)            # position 0: shared block use #1 on raw x
    x1 = r + T a0                 # unique adapter view, h -> d
    a1 = tanh(S x1 + b)           # position 1: shared block use #2 (same S, b)
    pred = q + w0 . a0 + w1 . a1  # unique heads on both position activations

Flat layout (see shared_layout): S is h*d shared matrix, b is h shared bias;
T is d*h unique adapter matrix and r is d adapter bias; w0/w1 are h unique
head weights and q the scalar bias.  Total = 2*d*h + 2*h + d + 1; the shared
group is h*d + h values.

The shared group ``(S, b)`` is read from one immutable step snapshot at both
positions and for every microbatch.  The local backward contributions of the
two uses are accumulated into the *same* gradient slots and the flat parameter
vector is updated exactly once per step.  The result therefore exposes the two
position contributions separately (``position_gradients``) so acceptance can
check them site by site instead of only comparing the final loss.

Execution stays a single-process, deterministic, order-independent reduction:
microbatches are processed in submission order, every sample is returned under
its original sample identity, and no parameter is mutated in place.
"""
import hashlib
import math
import random

from training import checked_result, samples


PARAMETER_VERSION = 0


def shared_layout(d, h):
    """Return flat-vector slice ranges for the tied two-position model.

    Layout (all row-major):
        S : h*d shared matrix, used at both positions (output j, input k)
        b : h    shared bias, used at both positions
        T : d*h  unique adapter matrix (output k, input j)
        r : d    unique adapter bias
        w0: h    unique head weights on position-0 activation a0
        w1: h    unique head weights on position-1 activation a1
        q : 1    unique scalar head bias
    """
    if any(type(n) is not int or n <= 0 for n in (d, h)):
        raise ValueError('positive integer dimensions required')
    layout = {}
    cursor = 0
    for name, size in (('S', h * d), ('b', h), ('T', d * h), ('r', d),
                       ('w0', h), ('w1', h), ('q', 1)):
        layout[name] = [cursor, cursor + size]
        cursor += size
    layout['total'] = cursor
    layout['shared_count'] = h * d + h
    return layout


def initialize_shared(inputs=8, hidden=12, seed=7):
    """Initialize the tied model with the same uniform range as training.initialize."""
    layout = shared_layout(inputs, hidden)
    rng = random.Random(seed)
    return {'inputs': inputs, 'hidden': hidden,
            'values': [rng.uniform(-.2, .2) for _ in range(layout['total'])]}


# Same sample generator as the rest of the lab; re-exported for convenience.
shared_samples = samples


def validate_shared(p, data, lr):
    d, h = p['inputs'], p['hidden']
    if any(type(n) is not int or n <= 0 for n in (d, h)):
        raise ValueError('positive integer dimensions required')
    expected = shared_layout(d, h)['total']
    values = p.get('values')
    if not isinstance(values, list) or len(values) != expected or not all(
            math.isfinite(v) for v in values):
        raise ValueError('invalid shared parameters')
    if not data or not math.isfinite(lr) or lr < 0:
        raise ValueError('invalid batch or learning rate')
    identities = set()
    for identity, x, target in data:
        if identity in identities or len(x) != d or not all(
                math.isfinite(v) for v in [*x, target]):
            raise ValueError('duplicate sample ID, shape mismatch or nonfinite sample')
        identities.add(identity)


def checked_shared_result(result):
    """Reject NaN/Inf in every returned numeric structure, including site splits."""
    flat = [result['loss'], *result['outputs'], *result['gradients'],
            *result['parameters']]
    for site_gradients in result['position_gradients']:
        flat.extend(site_gradients)
    flat.extend(result['outputs_by_id'].values())
    if not all(math.isfinite(v) for v in flat):
        raise ValueError('nonfinite shared-training result: input magnitude or update overflow')
    return result


def _fingerprint(values):
    # repr round-trips every float exactly and is stable within the Python
    # implementation; the digest labels the exact shared state both reads use.
    return hashlib.sha256(repr(tuple(values)).encode('utf-8')).hexdigest()


def train_shared_step(p, data, microbatch=16, lr=.03):
    """One synchronous SGD step with the shared group used at two positions.

    Returns loss, original-order outputs plus an identity-keyed output map,
    the summed full gradient and the single updated parameter vector, the two
    per-position gradient contributions, version/fingerprint read records and
    an event trace marking the parameter version read at every use.
    """
    if type(microbatch) is not int or microbatch <= 0:
        raise ValueError('positive integer microbatch required')
    validate_shared(p, data, lr)
    d, h = p['inputs'], p['hidden']
    w = p['values']
    layout = shared_layout(d, h)
    s0, _ = layout['S']
    b0, _ = layout['b']
    t0, _ = layout['T']
    r0, _ = layout['r']
    w0_head, _ = layout['w0']
    w1_head, _ = layout['w1']
    q0 = layout['q'][0]
    total = layout['total']

    # One immutable step snapshot: both positions and all microbatches read
    # these exact shared values; w itself is never modified.
    shared_snapshot = w[s0:s0 + h * d] + w[b0:b0 + h]
    fingerprint = _fingerprint(shared_snapshot)

    n = len(data)
    chunks = [data[i:i + microbatch] for i in range(0, n, microbatch)]
    grad = [0.0] * total
    position_gradients = [[0.0] * total for _ in range(2)]
    outputs = []
    outputs_by_id = {}
    loss = 0.0
    events = []

    def event(microbatch_index, position, phase):
        return {'microbatch': microbatch_index, 'position': position, 'phase': phase,
                'parameter_version': PARAMETER_VERSION,
                'parameter_fingerprint': fingerprint}

    for microbatch_index, chunk in enumerate(chunks):
        records = []
        # ---- forward pass: both positions read the same shared snapshot ----
        for identity, x, target in chunk:
            # Position 0: shared block on the raw input x.
            a0 = [math.tanh(w[b0 + j]
                            + sum(w[s0 + j * d + k] * x[k] for k in range(d)))
                  for j in range(h)]
            # Unique adapter maps the position-0 activation back to a d-vector.
            x1 = [w[r0 + k]
                  + sum(w[t0 + k * h + j] * a0[j] for j in range(h))
                  for k in range(d)]
            # Position 1: the SAME shared S, b on the adapted view x1.
            a1 = [math.tanh(w[b0 + j]
                            + sum(w[s0 + j * d + k] * x1[k] for k in range(d)))
                  for j in range(h)]
            pred = (w[q0]
                    + sum(w[w0_head + j] * a0[j] for j in range(h))
                    + sum(w[w1_head + j] * a1[j] for j in range(h)))
            records.append((identity, target, x, a0, x1, a1, pred))
        events.append(event(microbatch_index, 0, 'forward'))
        events.append(event(microbatch_index, 1, 'forward'))

        # ---- backward pass, reverse position order; contributions accumulate ----
        for identity, target, x, a0, x1, a1, pred in records:
            residual = pred - target
            loss += residual * residual / n
            dy = 2.0 * residual / n
            outputs.append(pred)
            outputs_by_id[identity] = pred

            grad[q0] += dy
            for j in range(h):
                grad[w0_head + j] += dy * a0[j]
                grad[w1_head + j] += dy * a1[j]

            # Adjoint at the position-1 pre-activation z1.
            d1 = [dy * w[w1_head + j] * (1.0 - a1[j] * a1[j]) for j in range(h)]
            for j in range(h):
                dj = d1[j]
                position_gradients[1][b0 + j] += dj
                grad[b0 + j] += dj
                for k in range(d):
                    contribution = dj * x1[k]
                    position_gradients[1][s0 + j * d + k] += contribution
                    grad[s0 + j * d + k] += contribution

            # Backpropagate through the position-1 shared linear into x1.
            dx1 = [sum(d1[j] * w[s0 + j * d + k] for j in range(h)) for k in range(d)]
            for k in range(d):
                grad[r0 + k] += dx1[k]
                for j in range(h):
                    grad[t0 + k * h + j] += dx1[k] * a0[j]

            # Adjoint at the position-0 pre-activation z0: direct w0 path plus
            # the gradient arriving through the unique adapter and position 1.
            da0 = [dy * w[w0_head + j]
                   + sum(dx1[k] * w[t0 + k * h + j] for k in range(d))
                   for j in range(h)]
            d0 = [da0[j] * (1.0 - a0[j] * a0[j]) for j in range(h)]
            for j in range(h):
                dj = d0[j]
                position_gradients[0][b0 + j] += dj
                grad[b0 + j] += dj
                for k in range(d):
                    contribution = dj * x[k]
                    position_gradients[0][s0 + j * d + k] += contribution
                    grad[s0 + j * d + k] += contribution

        events.append(event(microbatch_index, 1, 'backward'))
        events.append(event(microbatch_index, 0, 'backward'))

    # Exactly one update, after every use site and every microbatch contributed.
    parameters = [value - lr * gradient for value, gradient in zip(w, grad)]
    result = {
        'loss': loss,
        'outputs': outputs,
        'gradients': grad,
        'parameters': parameters,
        'sample_ids': [row[0] for row in data],
        'outputs_by_id': outputs_by_id,
        'microbatches': [[row[0] for row in chunk] for chunk in chunks],
        'microbatch_size': microbatch,
        'events': events,
        'position_gradients': position_gradients,
        'shared_contributions': {
            'S': [[position_gradients[site][s0 + j * d + k]
                   for j in range(h) for k in range(d)] for site in range(2)],
            'b': [[position_gradients[site][b0 + j] for j in range(h)]
                  for site in range(2)],
        },
        'parameter_version': PARAMETER_VERSION,
        'parameter_fingerprint': fingerprint,
        'parameter_reads': [
            {'position': 0, 'parameter_version': PARAMETER_VERSION,
             'parameter_fingerprint': fingerprint, 'shared_parameter_count': h * d + h},
            {'position': 1, 'parameter_version': PARAMETER_VERSION,
             'parameter_fingerprint': fingerprint, 'shared_parameter_count': h * d + h},
        ],
        'layout': {name: list(layout[name])
                   for name in ('S', 'b', 'T', 'r', 'w0', 'w1', 'q')},
        'total_parameters': layout['total'],
        'shared_parameter_count': layout['shared_count'],
    }
    return checked_shared_result(result)


def reference_shared_step(p, data, lr=.03):
    """Independent whole-batch scalar reference with columnwise fsum reduction.

    Uses a separate forward loop and exact-ish column reductions; returns the
    same site-decomposed gradients so partition/order variants can be checked
    against one whole-batch oracle.
    """
    validate_shared(p, data, lr)
    d, h = p['inputs'], p['hidden']
    w = p['values']
    layout = shared_layout(d, h)
    s0, _ = layout['S']
    b0, _ = layout['b']
    t0, _ = layout['T']
    r0, _ = layout['r']
    w0_head, _ = layout['w0']
    w1_head, _ = layout['w1']
    q0 = layout['q'][0]
    n = len(data)

    a0_all, x1_all, a1_all, predictions = [], [], [], []
    for _, x, _ in data:
        a0 = [math.tanh(w[b0 + j]
                        + sum(w[s0 + j * d + k] * x[k] for k in range(d)))
              for j in range(h)]
        x1 = [w[r0 + k]
              + sum(w[t0 + k * h + j] * a0[j] for j in range(h))
              for k in range(d)]
        a1 = [math.tanh(w[b0 + j]
                        + sum(w[s0 + j * d + k] * x1[k] for k in range(d)))
              for j in range(h)]
        pred = (w[q0]
                + sum(w[w0_head + j] * a0[j] for j in range(h))
                + sum(w[w1_head + j] * a1[j] for j in range(h)))
        a0_all.append(a0)
        x1_all.append(x1)
        a1_all.append(a1)
        predictions.append(pred)

    loss = math.fsum(
        (predictions[i] - data[i][2]) ** 2 for i in range(n)) / n
    dy = [2.0 * (predictions[i] - data[i][2]) / n for i in range(n)]

    d1 = [[dy[i] * w[w1_head + j] * (1.0 - a1_all[i][j] ** 2)
           for j in range(h)] for i in range(n)]
    dx1 = [[math.fsum(d1[i][j] * w[s0 + j * d + k] for j in range(h))
            for k in range(d)] for i in range(n)]
    d0 = []
    for i in range(n):
        row = []
        for j in range(h):
            da0 = (dy[i] * w[w0_head + j]
                   + math.fsum(dx1[i][k] * w[t0 + k * h + j] for k in range(d)))
            row.append(da0 * (1.0 - a0_all[i][j] ** 2))
        d0.append(row)

    grad = [0.0] * layout['total']
    position_gradients = [[0.0] * layout['total'] for _ in range(2)]
    for j in range(h):
        g0_b = math.fsum(d0[i][j] for i in range(n))
        g1_b = math.fsum(d1[i][j] for i in range(n))
        position_gradients[0][b0 + j] = g0_b
        position_gradients[1][b0 + j] = g1_b
        grad[b0 + j] = g0_b + g1_b
        grad[w0_head + j] = math.fsum(dy[i] * a0_all[i][j] for i in range(n))
        grad[w1_head + j] = math.fsum(dy[i] * a1_all[i][j] for i in range(n))

    for j in range(h):
        for k in range(d):
            index = s0 + j * d + k
            g0_s = math.fsum(d0[i][j] * data[i][1][k] for i in range(n))
            g1_s = math.fsum(d1[i][j] * x1_all[i][k] for i in range(n))
            position_gradients[0][index] = g0_s
            position_gradients[1][index] = g1_s
            grad[index] = g0_s + g1_s

    for k in range(d):
        grad[r0 + k] = math.fsum(dx1[i][k] for i in range(n))
        for j in range(h):
            grad[t0 + k * h + j] = math.fsum(
                dx1[i][k] * a0_all[i][j] for i in range(n))
    grad[q0] = math.fsum(dy)

    parameters = [value - lr * gradient for value, gradient in zip(w, grad)]
    return checked_shared_result({
        'loss': loss,
        'outputs': predictions,
        'gradients': grad,
        'parameters': parameters,
        'position_gradients': position_gradients,
        'outputs_by_id': {identity: predictions[i]
                          for i, (identity, _, _) in enumerate(data)},
    })


def duplicated_shared_update(p, data, microbatch=16, lr=.03):
    """Materialize the naive two-independent-copies outcome for the audit.

    The anti-pattern represents the two uses as separate parameter slots that
    each receive only their own site contribution and are updated separately
    from the same initial state.  This helper derives those two copy updates
    from the kernel's verified site decomposition and compares them with the
    single tied update.  A nonzero ``max_copy_abs_diff`` is exactly the state
    divergence the shared kernel prevents.
    """
    result = train_shared_step(p, data, microbatch, lr)
    d, h = p['inputs'], p['hidden']
    layout = shared_layout(d, h)
    s0, s1 = layout['S']
    b0, b1 = layout['b']
    shared_initial = p['values'][s0:s1] + p['values'][b0:b1]

    def site_shared_gradient(site):
        site_grad = result['position_gradients'][site]
        return site_grad[s0:s1] + site_grad[b0:b1]

    copy_gradients = [site_shared_gradient(0), site_shared_gradient(1)]
    updated_copies = [
        [value - lr * gradient for value, gradient in zip(shared_initial, copy_gradients[site])]
        for site in range(2)
    ]
    tied_updated = [
        value - lr * (copy_gradients[0][i] + copy_gradients[1][i])
        for i, value in enumerate(shared_initial)
    ]
    copy_diff = [abs(a - b) for a, b in zip(updated_copies[0], updated_copies[1])]
    return {
        'shared_initial': shared_initial,
        'copy_gradients': copy_gradients,
        'updated_copies': updated_copies,
        'tied_updated_shared': tied_updated,
        'max_copy_abs_diff': max(copy_diff, default=0.0),
        'copies_diverge': any(diff > 0.0 for diff in copy_diff),
    }
