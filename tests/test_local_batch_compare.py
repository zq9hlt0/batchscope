import copy
import json
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from batchscope import InvalidPlan, compare_local_batches, compare_plans
from test_batches import independent_batches
from test_core import plan


class LocalBatchComparison(unittest.TestCase):
    def test_same_ownership_order_and_batch_count_different_boundaries(self):
        before = plan(5, ranks=1, batch_size=3)
        after = {**before, 'batch_size': 4}
        compare = compare_plans(before, after)
        self.assertFalse(compare['input_order_changed'])
        self.assertEqual(compare['ids'], [])
        self.assertEqual(compare['rank_batches'], [{'rank': 0, 'before': 2, 'after': 2, 'delta': 0}])
        report = compare_local_batches(before, after)
        self.assertEqual(report['status'], 'CHANGED_LOCAL_BATCHES')
        self.assertEqual(report['differences'], [{'rank': 0, 'worker': None,
            'before_batches': 2, 'after_batches': 2, 'first_difference': {
                'index': 0, 'before_size': 3, 'after_size': 4,
                'first_id_index': 3, 'before_id': None, 'after_id': 'id-3'}}])

    def test_different_order_in_later_batch_even_when_accounting_unchanged(self):
        before = plan(5, ranks=1, batch_size=3)
        after = {**before, 'ids': ['id-0', 'id-1', 'id-2', 'id-4', 'id-3']}
        self.assertEqual(compare_plans(before, after)['status'], 'SAME_ACCOUNTING')
        result = compare_local_batches(before, after)
        self.assertEqual(result['differences'][0]['first_difference'], {
            'index': 1, 'before_size': 2, 'after_size': 2,
            'first_id_index': 0, 'before_id': 'id-3', 'after_id': 'id-4'})

    def test_equal_large_prefix_has_bounded_witness(self):
        before = plan(4096, ranks=1, batch_size=4096)
        after = {**before, 'batch_size': 4095}
        report = compare_local_batches(before, after)
        self.assertLess(len(json.dumps(report)), 1000)
        self.assertEqual(report['differences'][0]['first_difference'], {
            'index': 0, 'before_size': 4096, 'after_size': 4095,
            'first_id_index': 4095, 'before_id': 'id-4095', 'after_id': None})

    def test_extra_batch_after_equal_prefix(self):
        before = plan(5, ranks=1, batch_size=3, loader_drop_last=True)
        after = {**before, 'loader_drop_last': False}
        first = compare_local_batches(before, after)['differences'][0]['first_difference']
        self.assertEqual(first, {'index': 1, 'before_size': None, 'after_size': 2,
                                'first_id_index': 0, 'before_id': None, 'after_id': 'id-3'})

    def test_mode_changes_use_exact_consumer_keys_and_ignore_unused_consumers(self):
        before = plan(1, ranks=1, batch_size=2)
        after = plan(1, mode='iterable_strided', ranks=1, workers=2, batch_size=2)
        result = compare_local_batches(before, after)
        self.assertEqual([(d['rank'], d['worker'], d['before_batches'], d['after_batches'])
                          for d in result['differences']], [(0, None, 1, None), (0, 0, None, 1)])
        left = plan(0, ranks=2)
        right = plan(0, mode='iterable_strided', ranks=1, workers=9)
        result = compare_local_batches(left, right)
        self.assertEqual(result['status'], 'SAME_LOCAL_BATCHES')
        self.assertEqual(result['before']['coverage_status'], 'EMPTY_UNIVERSE')
        self.assertEqual(result['differences'], [])

    def test_known_replicating_plan_can_match_itself(self):
        p = plan(3, mode='iterable_replicated', ranks=2, workers=2)
        result = compare_local_batches(p, p)
        self.assertEqual(result['status'], 'SAME_LOCAL_BATCHES')
        self.assertEqual(result['before']['coverage_status'], 'COVERAGE_CHANGED')

    def test_invalid_or_different_declared_universe_is_not_a_verdict(self):
        p = plan(2)
        for bad in (None, {}, {**p, 'batch_size': True}, {**p, 'ids': ['id-0', 'different']}):
            for pair in ((p, bad), (bad, p)):
                with self.subTest(pair=pair), self.assertRaises(InvalidPlan):
                    compare_local_batches(*pair)

    def test_seeded_pairs_against_independent_materialized_batches(self):
        rng = random.Random(987216)
        modes = ['distributed_map', 'iterable_strided', 'iterable_replicated']
        changed = unchanged = 0

        def fixture(n):
            p = plan(n, mode=rng.choice(modes), ranks=rng.randint(1, 4),
                     workers=rng.randint(1, 3), batch_size=rng.randint(1, 6),
                     loader_drop_last=rng.choice([True, False]),
                     sampler_drop_last=rng.choice([True, False]))
            rng.shuffle(p['ids'])
            return p

        def materialized(p):
            consumers = {(r, None if p['mode'] == 'distributed_map' else w): []
                         for r in range(p['ranks']) for w in range(p['workers'])}
            for batch in independent_batches(p):
                consumers[batch['rank'], batch['worker']].append(batch['ids'])
            return consumers

        for index in range(600):
            n = rng.randrange(11)
            left = fixture(n)
            right = copy.deepcopy(left) if index % 6 == 0 else fixture(n)
            saved = copy.deepcopy((left, right))
            a, b = materialized(left), materialized(right)
            expected = {}
            for key in a.keys() | b.keys():
                x, y = a.get(key, []), b.get(key, [])
                for batch in range(max(len(x), len(y))):
                    bx = x[batch] if batch < len(x) else []
                    by = y[batch] if batch < len(y) else []
                    if bx == by:
                        continue
                    for i in range(max(len(bx), len(by))):
                        px = bx[i] if i < len(bx) else None
                        py = by[i] if i < len(by) else None
                        if px != py:
                            break
                    expected[key] = (None if key not in a else len(x),
                                     None if key not in b else len(y),
                                     {'index': batch, 'before_size': len(bx) or None,
                                      'after_size': len(by) or None, 'first_id_index': i,
                                      'before_id': px, 'after_id': py})
                    break
            report = compare_local_batches(left, right)
            actual = {(item['rank'], item['worker']): (item['before_batches'], item['after_batches'],
                                                       item['first_difference'])
                      for item in report['differences']}
            self.assertEqual(actual, expected)
            self.assertEqual(len(report['differences']), len(expected))
            self.assertEqual(report['before']['local_batch_count'], sum(map(len, a.values())))
            self.assertEqual(report['after']['local_batch_count'], sum(map(len, b.values())))
            self.assertEqual(report['status'], 'CHANGED_LOCAL_BATCHES' if expected else 'SAME_LOCAL_BATCHES')
            self.assertEqual((left, right), saved)
            changed += bool(expected)
            unchanged += not expected
        self.assertGreater(changed, 300)
        self.assertGreater(unchanged, 100)

    def test_cli_exit_codes_and_schema(self):
        before = plan(5, ranks=1, batch_size=3)
        with tempfile.TemporaryDirectory() as root:
            left = Path(root) / 'left.json'
            right = Path(root) / 'right.json'
            left.write_text(json.dumps(before))
            for fixture, code in ((before, 0), ({**before, 'batch_size': 4}, 1), ({}, 2)):
                right.write_text(json.dumps(fixture))
                run = subprocess.run([sys.executable, '-m', 'batchscope', '--compare-local-batches',
                                      str(left), str(right)], capture_output=True, timeout=8)
                self.assertEqual(run.returncode, code, run.stderr)
                if code != 2:
                    self.assertEqual(json.loads(run.stdout)['schema'], 'batchscope-local-batch-comparison-v1')
                    self.assertFalse(run.stderr)
                else:
                    self.assertFalse(run.stdout)
