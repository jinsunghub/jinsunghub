import contextlib
import gc
import importlib.util
import io
import json
import os
from pathlib import Path
import random
import tempfile
import tracemalloc
import unittest

from compact_items import make_compact_items


class ToyTrainingAPI:
    @staticmethod
    def to_internal(factor, question):
        return dict(factor=factor, criteria=question['criteria'], t='choice')

    @staticmethod
    def build_head(tok, q, limit):
        return [11, 12, 13], [], []

    @staticmethod
    def target_from_expected(q, choice):
        return [int(value == choice) for value in q['criteria']]

    @staticmethod
    def make_item(tok, q, target, state, head_limit, limit):
        return dict(q=q, target=target, state_ids=state, qtype=0, k=len(target)), None

    @staticmethod
    def encode_state(tok, text, limit):
        return [ord(c) for c in text]


class CompactInputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        kit = Path(os.environ['LAYA_RESUME_KIT'])
        spec = importlib.util.spec_from_file_location('original_test_helpers', kit/'runtime_helpers.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        cls.old_make = staticmethod(module.make_items)
        cls.questions = {f'factor{i}': dict(criteria=['apply', 'avoid', 'neutral']) for i in range(8)}

    def fixture(self, path, count):
        with Path(path).open('w', encoding='utf-8') as stream:
            for index in range(count):
                stream.write(json.dumps(dict(id=str(index), query='\uac00\ub098\ub2e4\U0001f600' * (1 + index % 30),
                    choices={f: ['apply','avoid','neutral'][(index+i)%3] for i,f in enumerate(self.questions)}))+'\n')

    def build(self, path, count, compact):
        with contextlib.redirect_stdout(io.StringIO()):
            return (make_compact_items if compact else self.old_make)(ToyTrainingAPI, None, path, self.questions, count)

    def test_all_records_and_audit_match_unmodified_original_helper(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'train.jsonl'
            self.fixture(path, 100)
            old, old_audit = self.build(path, 100, False)
            compact, audit = self.build(path, 100, True)
            self.assertEqual(audit, old_audit)
            self.assertEqual(list(compact), old)
            self.assertGreater(max(compact.tokens), 65535)  # tokens are uint32, not uint16

    def test_index_slice_and_longest_item_match(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'train.jsonl'
            self.fixture(path, 40)
            old, _ = self.build(path, 40, False)
            compact, _ = self.build(path, 40, True)
            self.assertEqual(compact[-1], old[-1])
            self.assertEqual(compact[5:20:3], old[5:20:3])
            self.assertEqual(compact.longest_item(), max(old, key=lambda it: len(it['state_ids'])))
            with self.assertRaises(IndexError):
                compact[len(compact)]

    def test_seeded_record_order_is_unchanged(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'train.jsonl'
            self.fixture(path, 100)
            old, _ = self.build(path, 100, False)
            compact, _ = self.build(path, 100, True)
            indices = list(range(len(old)))
            random.Random(20261026).shuffle(indices)
            self.assertEqual([old[i] for i in indices], [compact[i] for i in indices])

    def test_compact_input_has_lower_peak_python_allocation(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'train.jsonl'
            self.fixture(path, 1000)
            peaks = []
            for compact in (False, True):
                gc.collect()
                tracemalloc.start()
                items, audit = self.build(path, 1000, compact)
                peaks.append(tracemalloc.get_traced_memory()[1])
                tracemalloc.stop()
                del items, audit
            self.assertLess(peaks[1], peaks[0] * 0.5)


if __name__ == '__main__':
    unittest.main()
