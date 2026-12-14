"""FP32 CPU-master AdamW, with explicit synchronous gradient/weight transfers."""
import ctypes
import os
from contextlib import contextmanager


@contextmanager
def keep_system_awake():
    """Prevent idle sleep for this process only; display may still turn off."""
    kernel = None
    if os.name == 'nt':
        kernel = ctypes.windll.kernel32
        kernel.SetThreadExecutionState.argtypes = [ctypes.c_uint]
        kernel.SetThreadExecutionState.restype = ctypes.c_uint
        if not kernel.SetThreadExecutionState(0x80000001):
            raise ctypes.WinError()
    try:
        yield
    finally:
        if kernel is not None:
            kernel.SetThreadExecutionState(0x80000000)


def host_memory():
    if os.name == "nt":
        class MemoryStatus(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                (name, ctypes.c_ulonglong) for name in
                ("total_physical", "available_physical", "total_pagefile", "available_pagefile",
                 "total_virtual", "available_virtual", "available_extended")]
        value = MemoryStatus()
        value.length = ctypes.sizeof(value)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(value)):
            raise ctypes.WinError()
        return value.total_physical, value.available_physical
    return (os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"),
            os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))


def require_memory(min_available_gib=7.0):
    total, available = host_memory()
    if total < 14 * 1024**3 or available < min_available_gib * 1024**3:
        raise RuntimeError("Insufficient host RAM: total %.2fGiB, available %.2fGiB; need >=14GiB total and >=%.1fGiB available."
                           % (total/1024**3, available/1024**3, min_available_gib))
    return dict(total_ram_gib=total/1024**3, available_ram_gib=available/1024**3)


class CpuAdamWOffload:
    def __init__(self, model, cfg, chunk_numel=262144):
        import torch
        self.torch = torch
        self.model = model
        self.pairs = []
        self.masters = {}
        self.sources = {}
        self.chunk_numel = int(chunk_numel)
        if self.chunk_numel <= 0:
            raise ValueError('Positive chunk size required')
        self.max_staged_elements = 0
        self._prepared = False
        encoder = []
        head = []
        for name, parameter in model.named_parameters():
            if not parameter.requires_grad:
                continue
            if parameter.dtype != torch.float32:
                raise RuntimeError("FP32 model required: " + name)
            master = torch.nn.Parameter(parameter.detach().to(device="cpu", copy=True), requires_grad=True)
            self.pairs.append((name, parameter, master))
            self.masters[name] = master
            self.sources[id(master)] = (name, parameter)
            (encoder if name.startswith("encoder.") else head).append(master)
        if not encoder or not head:
            raise RuntimeError("Both original encoder/head optimizer groups are required")
        owner = self
        class ChunkedAdamW(torch.optim.AdamW):
            @torch.no_grad()
            def step(self, closure=None):
                loss = None
                if closure is not None:
                    with torch.enable_grad():
                        loss = closure()
                owner._step_chunks()
                return loss
        self.optimizer = ChunkedAdamW([
            dict(params=encoder, lr=cfg["encoder_lr"]),
            dict(params=head, lr=cfg["head_lr"]),
        ], weight_decay=cfg["weight_decay"], foreach=False, fused=False)

    def force_cpu_serial(self):
        # Saved CUDA foreach choices must not turn into a tensor-list memory peak.
        for group in self.optimizer.param_groups:
            group["foreach"] = False
            group["fused"] = False
            group["capturable"] = False
            for parameter in group["params"]:
                if parameter.device.type != "cpu":
                    raise RuntimeError("Optimizer parameter was not offloaded")
        for state in self.optimizer.state.values():
            for value in state.values():
                if self.torch.is_tensor(value) and value.device.type != "cpu":
                    raise RuntimeError("Optimizer tensor was not offloaded")

    def pull_gradients(self):
        # Keep this entry point, but do not materialize full CPU gradient tensors.
        # Optimizer.step() copies and consumes only one small slice at a time.
        for name, parameter, master in self.pairs:
            if master.grad is not None:
                raise RuntimeError('Unexpected CPU master gradient: ' + name)
            if parameter.grad is not None and (parameter.grad.is_sparse or not parameter.grad.is_contiguous()):
                raise RuntimeError('Dense contiguous gradient required: ' + name)
        self._prepared = True

    def _step_chunks(self):
        from torch.optim.adamw import adamw
        torch = self.torch
        if not self._prepared:
            raise RuntimeError('Prepare gradients before optimizer.step()')
        for group in self.optimizer.param_groups:
            for master in group['params']:
                name, parameter = self.sources[id(master)]
                if parameter.grad is None:
                    continue
                state = self.optimizer.state[master]
                if not state:
                    state['step'] = torch.tensor(0.0, dtype=torch.float32, device='cpu')
                    state['exp_avg'] = torch.zeros_like(master)
                    state['exp_avg_sq'] = torch.zeros_like(master)
                    if group['amsgrad']:
                        state['max_exp_avg_sq'] = torch.zeros_like(master)
                if not master.is_contiguous() or not state['exp_avg'].is_contiguous() or not state['exp_avg_sq'].is_contiguous():
                    raise RuntimeError('Contiguous saved state required: ' + name)
                flat_master = master.view(-1)
                flat_gradient = parameter.grad.detach().view(-1)
                average = state['exp_avg'].view(-1)
                square_average = state['exp_avg_sq'].view(-1)
                maximum = state['max_exp_avg_sq'].view(-1) if group['amsgrad'] else None
                # Each slice must use the SAME per-parameter optimizer step.
                # The authoritative counter advances once, after all slices.
                previous_step = state['step'].clone()
                for start in range(0, master.numel(), self.chunk_numel):
                    stop = min(start + self.chunk_numel, master.numel())
                    gradient = flat_gradient[start:stop].to(device='cpu', copy=True)
                    self.max_staged_elements = max(self.max_staged_elements, gradient.numel())
                    local_step = previous_step.clone()
                    beta1, beta2 = group['betas']
                    adamw([flat_master[start:stop]], [gradient], [average[start:stop]],
                          [square_average[start:stop]], [maximum[start:stop]] if maximum is not None else [],
                          [local_step], foreach=False, fused=False, capturable=False, differentiable=False,
                          amsgrad=group['amsgrad'], beta1=beta1, beta2=beta2, lr=group['lr'],
                          weight_decay=group['weight_decay'], eps=group['eps'], maximize=group['maximize'])
                    del gradient, local_step
                state['step'].add_(1)
                del flat_gradient
                parameter.grad = None
        self._prepared = False

    def push_weights(self):
        with self.torch.no_grad():
            for name, parameter, master in self.pairs:
                target = parameter.view(-1)
                source = master.view(-1)
                for start in range(0, master.numel(), self.chunk_numel):
                    stop = min(start + self.chunk_numel, master.numel())
                    target[start:stop].copy_(source[start:stop])

    def checkpoint_weights(self):
        # Master weights already match the GPU weights after push_weights().
        # Reuse CPU storage rather than creating another full model-sized copy.
        result = {}
        for name, value in self.model.state_dict().items():
            result[name] = (self.masters[name].detach().float().contiguous() if name in self.masters
                            else value.detach().float().cpu().contiguous())
        return result
