import copy
import io
import json
import random
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from test_core import plan

from batchscope import InvalidPlan, compare_ownership, compare_plans


def modeled_occurrences(settings):
    """Assign small plans event by event independently of the implementation."""
    ids = settings['ids']
    ranks, workers, batch = (settings[k] for k in ('ranks', 'workers', 'batch_size'))
    mode = settings['mode']
    per_slot = {}
    if mode == 'distributed_map':
        length = len(ids)
        while length % ranks:
            length += -1 if settings['sampler_drop_last'] else 1
        for position in range(length):
            per_slot.setdefault((position % ranks, None), []).append(
                ids[position % len(ids)]
            )
    elif mode == 'iterable_strided':
        for position, identity in enumerate(ids):
            slot = position % (ranks * workers)
            per_slot.setdefault(divmod(slot, workers), []).append(identity)
    else:
        for rank in range(ranks):
            for worker in range(workers):
                per_slot[rank, worker] = list(ids)
    result = Counter()
    for (rank, worker), seq in per_slot.items():
        for start in range(0, len(seq), batch):
            chunk = seq[start : start + batch]
            if len(chunk) < batch and settings['loader_drop_last']:
                continue
            for x in chunk:
                result[rank, worker, x] += 1
    return result


class OwnershipTests(unittest.TestCase):
    def test_agreeing_counts_can_hide_rank_swap(self):
        before = plan(4, ranks=2)
        after = dict(before, ids=list(reversed(before['ids'])))
        self.assertEqual(compare_plans(before, after)['status'], 'SAME_ACCOUNTING')
        audit = compare_ownership(before, after)
        self.assertEqual(audit['status'], 'CHANGED_OWNERSHIP')
        self.assertEqual(audit['accounting_status'], 'SAME_ACCOUNTING')
        self.assertEqual(audit['changed_consumer_count'], 2)
        self.assertEqual(audit['changed_identity_count'], 4)
        self.assertEqual(audit['changed_pair_count'], 8)
        self.assertEqual(audit['emitted_gain_occurrences'], 4)
        self.assertEqual(audit['emitted_loss_occurrences'], 4)
        self.assertEqual(
            audit['examples'][0],
            dict(rank=0, worker=None, id='id-0', before=1, after=0),
        )
        self.assertEqual(
            audit['examples'][1],
            dict(rank=0, worker=None, id='id-1', before=0, after=1),
        )

    def test_order_can_change_without_ownership_change(self):
        before = plan(4, ranks=2)
        after = dict(before, ids=before['ids'][2:] + before['ids'][:2])
        r = compare_ownership(before, after)
        self.assertEqual(r['status'], 'SAME_OWNERSHIP')
        self.assertTrue(r['input_order_changed'])
        self.assertEqual(r['examples'], [])

    def test_report_cap_without_losing_counts(self):
        before = plan(100, ranks=2)
        after = dict(before, ids=list(reversed(before['ids'])))
        r = compare_ownership(before, after)
        self.assertEqual(r['changed_pair_count'], 200)
        self.assertEqual(len(r['examples']), 32)
        self.assertEqual(r['examples_omitted'], 168)
        self.assertEqual([v['id'] for v in r['examples']], before['ids'][:32])
        self.assertEqual({v['rank'] for v in r['examples']}, {0})

    def test_unsupported_identity_and_map_worker_not_worker_zero(self):
        before = plan(2, ranks=1)
        after = plan(2, ranks=1, mode='iterable_strided')
        r = compare_ownership(before, after)
        self.assertEqual(r['changed_consumer_count'], 2)
        self.assertEqual([v['worker'] for v in r['examples']], [None, None, 0, 0])
        self.assertEqual(
            compare_ownership(plan(0), plan(0))['status'], 'SAME_OWNERSHIP'
        )
        for invalid in ({}, None, plan(3)):
            with self.assertRaises(InvalidPlan):
                compare_ownership(before, invalid)

    def test_seeded_independent_event_oracle(self):
        rng = random.Random(7123)
        modes = ('distributed_map', 'iterable_strided', 'iterable_replicated')
        for _ in range(500):
            n = rng.randrange(19)
            a, b = [
                plan(
                    n,
                    mode=rng.choice(modes),
                    ranks=rng.randrange(1, 5),
                    workers=rng.randrange(1, 4),
                    batch_size=rng.randrange(1, 6),
                    loader_drop_last=rng.choice((False, True)),
                )
                for _ in range(2)
            ]
            for target in (a, b):
                if target['mode'] == 'distributed_map':
                    target['sampler_drop_last'] = rng.choice((False, True))
                rng.shuffle(target['ids'])
            originals = copy.deepcopy((a, b))
            x, y = modeled_occurrences(a), modeled_occurrences(b)
            diffs = {k for k in x.keys() | y.keys() if x[k] != y[k]}
            order = {identity: index for index, identity in enumerate(a['ids'])}
            ranked = sorted(
                diffs, key=lambda k: (k[0], -1 if k[1] is None else k[1], order[k[2]])
            )
            r = compare_ownership(a, b)
            self.assertEqual(r['changed_pair_count'], len(diffs))
            self.assertEqual(r['changed_identity_count'], len({k[2] for k in diffs}))
            self.assertEqual(r['changed_consumer_count'], len({k[:2] for k in diffs}))
            self.assertEqual(r['emitted_gain_occurrences'], sum((y - x).values()))
            self.assertEqual(r['emitted_loss_occurrences'], sum((x - y).values()))
            self.assertEqual(
                r['status'], 'CHANGED_OWNERSHIP' if diffs else 'SAME_OWNERSHIP'
            )
            self.assertEqual(
                r['examples'],
                [
                    dict(rank=k[0], worker=k[1], id=k[2], before=x[k], after=y[k])
                    for k in ranked[:32]
                ],
            )
            self.assertEqual((a, b), originals)

    def test_cli_and_output_failure(self):
        from batchscope.__main__ import main

        class Short(io.StringIO):
            def write(self, text):
                return super().write(text[:9])

        with tempfile.TemporaryDirectory() as tmp:
            before, after = (Path(tmp, f'{name}.json') for name in ('before', 'after'))
            a = plan(4)
            before.write_text(json.dumps(a))
            after.write_text(json.dumps(dict(a, ids=list(reversed(a['ids'])))))
            command = [
                sys.executable,
                '-m',
                'batchscope',
                '--compare-ownership',
                str(before),
            ]

            def run(path):
                return subprocess.run(
                    command + [str(path)], capture_output=True, timeout=5
                )

            self.assertEqual(run(before).returncode, 0)
            got = run(after)
            self.assertEqual(got.returncode, 1)
            self.assertEqual(
                json.loads(got.stdout)['schema'], 'batchscope-ownership-comparison-v1'
            )
            after.write_text(json.dumps(plan(2)))
            got = run(after)
            self.assertEqual((got.returncode, got.stdout), (2, b''))
            with (
                patch.object(sys, 'argv', command[2:] + [str(before)]),
                patch.object(sys, 'stdout', Short()),
                patch.object(sys, 'stderr', io.StringIO()),
            ):
                self.assertEqual(main(), 2)
