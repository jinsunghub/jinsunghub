"""CPU-only invariants; these do not substitute for a PyTorch/CUDA resume test."""
import copy
import contextlib
import hashlib
import io
import json
from pathlib import Path
import random
import tempfile
import unittest

from resume_support import carry_history, validate_state, verify_backup


class ContinuationTests(unittest.TestCase):
    def setUp(self):
        self.protocol = dict(seed=20261026, total_updates=16667,
                             schedule_total_updates=16667, training=dict(min_lr=1e-7))
        self.audit = dict(train_sha256="a" * 64)
        self.last = dict(update=5500, metrics=dict(update=5500, all8_correct=950))
        self.state = dict(update=5500, next_global_record=528000, seed=20261026,
                          world_size=1, global_batch=96,
                          optimizer=dict(param_groups=[dict(lr=1e-6), dict(lr=3e-6)]),
                          scheduler=dict(T_max=16667, last_epoch=5500, eta_min=1e-7,
                                         _last_lr=[1e-6, 3e-6]),
                          python_rng=(), torch_cpu_rng=None, torch_cuda_rng=None,
                          option_rng=(), training=dict(min_lr=1e-7),
                          data_sha256="a" * 64, metrics=self.last["metrics"])

    def test_matching_checkpoint_is_accepted(self):
        self.assertEqual(validate_state(self.state, self.protocol, self.audit, self.last), 5500)

    def test_wrong_step_offset_data_or_configuration_are_rejected(self):
        for key, value in (("update", 2200), ("next_global_record", 527999),
                           ("world_size", 2), ("global_batch", 48), ("seed", 1),
                           ("data_sha256", "b" * 64), ("training", {}), ("metrics", {})):
            with self.subTest(key=key):
                state = copy.deepcopy(self.state)
                state[key] = value
                with self.assertRaises(RuntimeError):
                    validate_state(state, self.protocol, self.audit, self.last)

    def test_reset_scheduler_or_inconsistent_rates_are_rejected(self):
        for key, value in (("T_max", 10000), ("last_epoch", 0), ("eta_min", 0),
                           ("_last_lr", [9e-6, 9e-6])):
            state = copy.deepcopy(self.state)
            state["scheduler"][key] = value
            with self.assertRaises(RuntimeError):
                validate_state(state, self.protocol, self.audit, self.last)

    def test_history_is_carried_only_through_committed_update(self):
        with tempfile.TemporaryDirectory() as temp:
            backup = Path(temp) / "backup"
            run = Path(temp) / "new"
            backup.mkdir()
            run.mkdir()
            for name, updates in (("updates.jsonl", [5499, 5500, 5501]),
                                  ("validation-metrics.jsonl", [0, 2200, 5500, 5600])):
                (backup/name).write_text("".join(json.dumps(dict(update=u)) + "\n" for u in updates))
            originals = {p.name: p.read_bytes() for p in backup.iterdir()}
            before = carry_history(backup, run, 5500)
            self.assertEqual(before["update"], 0)
            self.assertEqual([json.loads(x)["update"] for x in (run/"updates.jsonl").read_text().splitlines()], [5499, 5500])
            self.assertEqual([json.loads(x)["update"] for x in (run/"validation-metrics.jsonl").read_text().splitlines()], [0, 2200, 5500])
            self.assertEqual({p.name: p.read_bytes() for p in backup.iterdir()}, originals)

    def test_duplicate_history_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            backup = Path(temp) / "backup"
            run = Path(temp) / "new"
            backup.mkdir()
            run.mkdir()
            (backup/"updates.jsonl").write_text('{"update":5500}\n{"update":5500}\n')
            with self.assertRaises(RuntimeError):
                carry_history(backup, run, 5500)

    def test_saved_option_rng_resumes_the_same_next_choices(self):
        rng = random.Random(20261026)
        labels = ["apply", "avoid", "neutral"]
        for _ in range(96):
            rng.shuffle(labels)
        saved = rng.getstate()
        expected = []
        for _ in range(96):
            labels = ["apply", "avoid", "neutral"]
            rng.shuffle(labels)
            expected.append(labels)
        resumed = random.Random(0)
        resumed.setstate(saved)
        actual = []
        for _ in range(96):
            labels = ["apply", "avoid", "neutral"]
            resumed.shuffle(labels)
            actual.append(labels)
        self.assertEqual(actual, expected)

    def test_backup_hashes_detect_corruption_before_state_loading(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            backup = root / 'paused_backup'
            for kind, update in [('last_checkpoint', 5500), ('best_checkpoint', 2200)]:
                folder = backup/kind
                for name in ('model.safetensors', 'training_state.pt', 'rl_agent_config.json',
                             'encoder/config.json', 'tokenizer/tokenizer.json', 'tokenizer/tokenizer_config.json'):
                    p = folder/name
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(b'test fixture only')
                model_hash = hashlib.sha256((folder/'model.safetensors').read_bytes()).hexdigest()
                (folder/'checkpoint.json').write_text(json.dumps(dict(update=update, sha256=model_hash)))
            for name in ('best-model.json', 'backup-receipt.json', 'updates.jsonl', 'validation-metrics.jsonl'):
                (backup/name).write_text(json.dumps(dict(sha256=model_hash)))
            files = [dict(file=p.relative_to(root).as_posix(), bytes=p.stat().st_size,
                          sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in backup.rglob('*') if p.is_file()]
            (root/'transfer-manifest.json').write_text(json.dumps(dict(state='transfer_verified', latest_update=5500, best_update=2200, files=files)))
            with contextlib.redirect_stdout(io.StringIO()):
                last, best = verify_backup(root)
            self.assertEqual((last['update'], best['update']), (5500, 2200))
            # Equal-size damage must still fail: the check cannot rely only on size.
            p = backup/'last_checkpoint/training_state.pt'
            content = p.read_bytes()
            p.write_bytes(bytes([content[0] ^ 1]) + content[1:])
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(RuntimeError, 'Wrong hash'):
                verify_backup(root)


if __name__ == "__main__":
    unittest.main()
