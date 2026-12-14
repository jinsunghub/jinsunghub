"""Real PyTorch CPU regression tests; no claim of CUDA memory validation."""
import copy
import io
import random
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import torch
from cpu_offload import CpuAdamWOffload
from resume_support import restore_states


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Dropout(0.2))
        self.head = torch.nn.Linear(8, 2)
        self.unused = torch.nn.Parameter(torch.ones(2))
        self.register_buffer('buffer', torch.tensor([3.0]))

    def forward(self, x):
        return self.head(self.encoder(x))


CFG = dict(encoder_lr=1e-3, head_lr=2e-3, weight_decay=0.01)
# Only arithmetic comparisons between whole-tensor and sliced FP32 execution
# use this tolerance. Loaded bytes, copies, counters and RNGs remain exact.
FP32_RTOL = 1e-6
FP32_ATOL = 1e-8


def plain_optimizer(model):
    return torch.optim.AdamW([
        dict(params=[p for n, p in model.named_parameters() if n.startswith('encoder.')], lr=CFG['encoder_lr']),
        dict(params=[p for n, p in model.named_parameters() if not n.startswith('encoder.')], lr=CFG['head_lr']),
    ], weight_decay=CFG['weight_decay'], foreach=False, fused=False)


def step(model, optimizer, scheduler, x, y, option_rng, offload=None):
    model.train()
    model.zero_grad(set_to_none=True)
    optimizer.zero_grad(set_to_none=True)
    options = [0, 1, 2]
    option_rng.shuffle(options)
    # Real accumulation plus dropout/RNG consumption, with identical ordering.
    for part in (slice(0, 2), slice(2, 4)):
        scale = 1.0 + 0.01 * options[0] + 0.01 * random.random()
        loss = ((model(x[part]) - y[part])**2).mean() * scale / 2
        loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=False)
    if offload:
        offload.pull_gradients()
    optimizer.step()
    if offload:
        offload.push_weights()
    scheduler.step()
    model.zero_grad(set_to_none=True)
    optimizer.zero_grad(set_to_none=True)


class CpuOffloadTests(unittest.TestCase):
    def test_continued_cpu_master_updates_match_uninterrupted_training(self):
        torch.manual_seed(31)
        random.seed(31)
        model = TinyModel()
        x, y = torch.randn(4, 4), torch.randn(4, 2)
        optimizer = plain_optimizer(model)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=12, eta_min=1e-5)
        option_rng = random.Random(31)
        for _ in range(5):
            step(model, optimizer, scheduler, x, y, option_rng)
        weights = copy.deepcopy(model.state_dict())
        state = dict(optimizer=copy.deepcopy(optimizer.state_dict()), scheduler=copy.deepcopy(scheduler.state_dict()),
                     python_rng=random.getstate(), option_rng=option_rng.getstate(),
                     torch_cpu_rng=torch.get_rng_state(), torch_cuda_rng=torch.get_rng_state())
        # Exercise the same safe deserialization used for the real checkpoint.
        stream = io.BytesIO()
        torch.save(state, stream)
        stream.seek(0)
        saved = torch.load(stream, map_location='cpu', weights_only=True)
        for _ in range(4):
            step(model, optimizer, scheduler, x, y, option_rng)
        expected = copy.deepcopy(model.state_dict())
        expected_optimizer = optimizer.state_dict()
        expected_python_rng = random.getstate()
        expected_torch_rng = torch.get_rng_state().clone()
        expected_option_rng = option_rng.getstate()

        resumed = TinyModel()
        resumed.load_state_dict(weights)
        offload = CpuAdamWOffload(resumed, CFG, chunk_numel=7)
        resumed_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(offload.optimizer, T_max=12, eta_min=1e-5)
        resumed_rng = random.Random(0)
        # Only the unavailable CUDA RNG operation is mocked; optimizer, schedule,
        # CPU RNG, gradients, serialization and model updates use real PyTorch.
        with mock.patch.object(torch.cuda, 'set_rng_state'):
            restore_states(torch, offload.optimizer, resumed_scheduler, resumed_rng, saved)
        # Check deserialization BEFORE any new arithmetic with bitwise equality.
        loaded = offload.optimizer.state_dict()
        self.assertEqual(loaded['param_groups'], saved['optimizer']['param_groups'])
        self.assertEqual(set(loaded['state']), set(saved['optimizer']['state']))
        for key, values in saved['optimizer']['state'].items():
            for name, tensor in values.items():
                torch.testing.assert_close(loaded['state'][key][name], tensor, rtol=0, atol=0)
        self.assertEqual(resumed_scheduler.state_dict(), saved['scheduler'])
        self.assertEqual(random.getstate(), saved['python_rng'])
        self.assertTrue(torch.equal(torch.get_rng_state(), saved['torch_cpu_rng']))
        self.assertEqual(resumed_rng.getstate(), saved['option_rng'])
        offload.force_cpu_serial()
        for _ in range(4):
            step(resumed, offload.optimizer, resumed_scheduler, x, y, resumed_rng, offload)
        parameter_names = dict(resumed.named_parameters())
        for name, value in resumed.state_dict().items():
            if name not in parameter_names or name == 'unused':
                torch.testing.assert_close(value, expected[name], rtol=0, atol=0)
            else:
                torch.testing.assert_close(value, expected[name], rtol=FP32_RTOL, atol=FP32_ATOL)
        actual_optimizer = offload.optimizer.state_dict()
        self.assertEqual(actual_optimizer['param_groups'], expected_optimizer['param_groups'])
        self.assertEqual(set(actual_optimizer['state']), set(expected_optimizer['state']))
        for key, value in expected_optimizer['state'].items():
            self.assertEqual(set(actual_optimizer['state'][key]), set(value))
            for name, tensor in value.items():
                if name == 'step':
                    torch.testing.assert_close(actual_optimizer['state'][key][name], tensor, rtol=0, atol=0)
                else:
                    torch.testing.assert_close(actual_optimizer['state'][key][name], tensor, rtol=FP32_RTOL, atol=FP32_ATOL)
        self.assertEqual(resumed_scheduler.state_dict(), scheduler.state_dict())
        self.assertEqual(random.getstate(), expected_python_rng)
        self.assertTrue(torch.equal(torch.get_rng_state(), expected_torch_rng))
        self.assertEqual(resumed_rng.getstate(), expected_option_rng)


    def test_chunked_update_agrees_with_independent_fp64_adamw_formula(self):
        model = TinyModel()
        offload = CpuAdamWOffload(model, CFG, chunk_numel=7)
        expected = {}
        for group in offload.optimizer.param_groups:
            for master in group['params']:
                name, parameter = offload.sources[id(master)]
                gradient = torch.linspace(-0.2, 0.3, master.numel(), dtype=torch.float32).reshape_as(master)
                moment = torch.full_like(master, 0.025)
                variance = torch.full_like(master, 0.003)
                offload.optimizer.state[master] = dict(step=torch.tensor(5500.0), exp_avg=moment.clone(), exp_avg_sq=variance.clone())
                parameter.grad = gradient.clone()
                beta1, beta2 = group['betas']
                m = beta1 * moment.double() + (1-beta1) * gradient.double()
                v = beta2 * variance.double() + (1-beta2) * gradient.double().square()
                denom = v.sqrt() / (1-beta2**5501)**0.5 + group['eps']
                weight = master.detach().double() * (1-group['lr']*group['weight_decay'])
                weight = weight - group['lr'] / (1-beta1**5501) * m / denom
                expected[name] = (weight.float(), m.float(), v.float())
        offload.pull_gradients()
        offload.optimizer.step()
        offload.push_weights()
        for name, parameter, master in offload.pairs:
            weight, moment, variance = expected[name]
            state = offload.optimizer.state[master]
            self.assertEqual(state['step'].item(), 5501.0)
            torch.testing.assert_close(parameter, weight, rtol=FP32_RTOL, atol=FP32_ATOL)
            torch.testing.assert_close(state['exp_avg'], moment, rtol=FP32_RTOL, atol=FP32_ATOL)
            torch.testing.assert_close(state['exp_avg_sq'], variance, rtol=FP32_RTOL, atol=FP32_ATOL)
        self.assertLessEqual(offload.max_staged_elements, 7)

    def test_cpu_masters_do_not_alias_model_parameters_and_preserve_missing_grad(self):
        model = TinyModel()
        offload = CpuAdamWOffload(model, CFG, chunk_numel=7)
        for _, parameter, master in offload.pairs:
            self.assertNotEqual(parameter.data_ptr(), master.data_ptr())
        model(torch.ones(1, 4)).sum().backward()
        offload.pull_gradients()
        for name, parameter, master in offload.pairs:
            self.assertIsNone(master.grad)  # no full CPU gradient tensors
            if name != 'unused':
                self.assertIsNotNone(parameter.grad)
        offload.optimizer.step()
        self.assertLessEqual(offload.max_staged_elements, 7)
        for name, parameter, master in offload.pairs:
            self.assertIsNone(parameter.grad)
            self.assertIsNone(master.grad)

    def test_checkpoint_weights_include_buffers_and_updated_cpu_masters(self):
        model = TinyModel()
        offload = CpuAdamWOffload(model, CFG, chunk_numel=7)
        model(torch.ones(1, 4)).sum().backward()
        offload.pull_gradients()
        offload.optimizer.step()
        offload.push_weights()
        checkpoint = offload.checkpoint_weights()
        self.assertEqual(set(checkpoint), set(model.state_dict()))
        other = TinyModel()
        other.load_state_dict(checkpoint, strict=True)
        for name, value in model.state_dict().items():
            torch.testing.assert_close(other.state_dict()[name], value, rtol=0, atol=0)

    def test_saved_foreach_flags_can_be_disabled_without_resetting_moments(self):
        model = TinyModel()
        offload = CpuAdamWOffload(model, CFG, chunk_numel=7)
        model(torch.ones(1, 4)).sum().backward()
        offload.pull_gradients()
        offload.optimizer.step()
        before = copy.deepcopy(offload.optimizer.state_dict()['state'])
        for group in offload.optimizer.param_groups:
            group['foreach'] = True
        offload.force_cpu_serial()
        self.assertTrue(all(g['foreach'] is False and g['fused'] is False for g in offload.optimizer.param_groups))
        for key, value in before.items():
            for name, tensor in value.items():
                torch.testing.assert_close(offload.optimizer.state_dict()['state'][key][name], tensor, rtol=0, atol=0)

    def test_checkpoint_can_be_read_by_real_safetensors(self):
        from safetensors.torch import save_file, load_file
        model = TinyModel()
        offload = CpuAdamWOffload(model, CFG, chunk_numel=7)
        model(torch.ones(1, 4)).sum().backward()
        offload.pull_gradients()
        offload.optimizer.step()
        offload.push_weights()
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'model.safetensors'
            save_file(offload.checkpoint_weights(), str(path))
            restored = TinyModel()
            restored.load_state_dict(load_file(str(path)), strict=True)
            for name, value in model.state_dict().items():
                torch.testing.assert_close(restored.state_dict()[name], value, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
