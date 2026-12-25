"""Inspect local batches from declared plans or explicitly supplied receipts."""
from itertools import zip_longest

from .core import InvalidPlan, MAX_ASSIGNMENTS, _analyze, integer
from .receipts import audit_receipts


def _chunks(sequence, size):
    for offset in range(0, len(sequence), size):
        yield sequence[offset:offset + size]


def _first_local_batch_difference(before, after):
    for index, (left, right) in enumerate(zip_longest(before, after)):
        if left == right:
            continue
        item, before_id, after_id = next(
            (i, old, new) for i, (old, new) in
            enumerate(zip_longest(left or (), right or ())) if old != new
        )
        return {'index': index, 'before_size': None if left is None else len(left),
                'after_size': None if right is None else len(right),
                'first_id_index': item, 'before_id': before_id, 'after_id': after_id}
    return None


def compare_local_batches(before, after):
    """Compare prospective ordered local batches on the same declared universe."""
    before_sequences, after_sequences = {}, {}
    left = _analyze(before, emission_sequences=before_sequences)
    right = _analyze(after, emission_sequences=after_sequences)
    if set(before['ids']) != set(after['ids']):
        raise InvalidPlan('comparison requires the same declared ID universe')

    left_counts = {(c['rank'], c['worker']): c['batches'] for c in left['consumers']}
    right_counts = {(c['rank'], c['worker']): c['batches'] for c in right['consumers']}
    differences = []
    keys = sorted(left_counts.keys() | right_counts.keys(),
                  key=lambda key: (key[0], -1 if key[1] is None else key[1]))
    for key in keys:
        witness = _first_local_batch_difference(
            _chunks(before_sequences.get(key, ()), before['batch_size']),
            _chunks(after_sequences.get(key, ()), after['batch_size']))
        if witness is not None:
            rank, worker = key
            differences.append({'rank': rank, 'worker': worker,
                                'before_batches': left_counts.get(key),
                                'after_batches': right_counts.get(key),
                                'first_difference': witness})
    return {'schema': 'batchscope-local-batch-comparison-v1',
            'status': 'CHANGED_LOCAL_BATCHES' if differences else 'SAME_LOCAL_BATCHES',
            'universe_size': left['universe_size'],
            'before': {'model': left['model'], 'coverage_status': left['status'],
                       'local_batch_count': sum(left_counts.values())},
            'after': {'model': right['model'], 'coverage_status': right['status'],
                      'local_batch_count': sum(right_counts.values())},
            'differences': differences,
            'scope': 'Prospective nonempty local batches only; no global order, runtime '
                     'consumption, sample contents, optimizer updates, collectives, '
                     'or exactly-once guarantee.'}


def audit_batches(plan, batches):
    """Audit supplied complete batches in each consumer's local order.

    Cross-consumer interleaving is ignored. Batches must be nonempty. Flattened
    ordered receipt evidence is retained separately, not confused with boundary
    agreement or proof of actual training behavior.
    """
    sequences = {}
    _analyze(plan, emission_sequences=sequences)
    if type(batches) is not list or len(batches) > MAX_ASSIGNMENTS:
        raise InvalidPlan(f'batches must be an array of at most {MAX_ASSIGNMENTS} batches')
    observed = {consumer: [] for consumer in sequences}
    receipts = []
    for batch in batches:
        if type(batch) is not dict or set(batch) != {'ids', 'rank', 'worker'}:
            raise InvalidPlan('each batch must contain exactly ids, rank, worker')
        rank = integer(batch['rank'], 'batch rank', 0, plan['ranks'] - 1)
        worker = batch['worker']
        if plan['mode'] == 'distributed_map':
            if worker is not None:
                raise InvalidPlan('map batches require worker: null')
        else:
            integer(worker, 'batch worker', 0, plan['workers'] - 1)
        ids = batch['ids']
        if type(ids) is not list or not ids:
            raise InvalidPlan('batch ids must be a nonempty array')
        if len(receipts) + len(ids) > MAX_ASSIGNMENTS:
            raise InvalidPlan(f'batches exceed {MAX_ASSIGNMENTS} total occurrences')
        for identity in ids:
            if type(identity) is not str or not identity or len(identity) > 256:
                raise InvalidPlan('batch ID must be a nonempty string of at most 256 characters')
            receipts.append({'id': identity, 'rank': rank, 'worker': worker})
        observed[rank, worker].append(ids)
    ordered = audit_receipts(plan, receipts, check_order=True)
    differences = []
    expected_total = 0
    size = plan['batch_size']
    for (rank, worker), sequence in sequences.items():
        expected = list(_chunks(sequence, size))
        got = observed[rank, worker]
        expected_total += len(expected)
        first = next((i for i in range(max(len(expected), len(got)))
                      if (expected[i] if i < len(expected) else None) !=
                         (got[i] if i < len(got) else None)), None)
        if first is not None:
            differences.append({'rank': rank, 'worker': worker,
                                'expected_batches': len(expected), 'observed_batches': len(got),
                                'first_difference': {
                                    'index': first,
                                    'expected_ids': expected[first] if first < len(expected) else None,
                                    'observed_ids': list(got[first]) if first < len(got) else None}})
    return {
        'schema': 'batchscope-batch-receipts-v1',
        'status': ('MATCHED_BATCH_RECEIPTS' if not differences and
                   ordered['status'] == 'MATCHED_ORDERED_RECEIPTS' else 'BATCH_RECEIPT_MISMATCH'),
        'expected_batches': expected_total, 'observed_batches': len(batches),
        'boundary_differences': differences, 'ordered_receipts': ordered,
        'scope': 'Conditional on complete supplied nonempty batches in each modeled consumer order. '
                 'No global order, provenance, runtime consumption, contents, optimizer updates, '
                 'synchronized collectives or exactly-once guarantee.',
    }
