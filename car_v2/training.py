"""Shared CPU reference trainer. Native encoders and models stay behind adapters.

Sampling is epoch-shuffled and independent of model RNG. Checkpoints resume
exactly at an optimizer-step boundary, with strict run/data/config identity.
"""
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
import os
import tempfile
from typing import Protocol, Any

import torch
import torch.nn.functional as F

from .contracts import EvaluationContext, Position


class TrainableAdapter(Protocol):
    model: torch.nn.Module
    identity: str
    device: str

    def encode_batch(self, positions: tuple[Position, ...], context: EvaluationContext) -> tuple[Any, tuple[tuple[str, ...], ...]]: ...
    def forward_batch(self, batch: Any) -> tuple[torch.Tensor, torch.Tensor]: ...


@dataclass(frozen=True)
class TrainingExample:
    sample_id: str
    game_id: str
    position: Position
    target_action: str
    target_value: float

    def validate(self):
        if not self.sample_id or not self.game_id:
            raise ValueError("Sample and game identity required")
        if not math.isfinite(self.target_value) or not -1 <= self.target_value <= 1:
            raise ValueError("Invalid side-to-move value target")
        if self.position.terminal_value() is not None:
            raise ValueError("Terminal training example")
        if self.target_action not in self.position.legal_actions():
            raise ValueError("Illegal policy target")


@dataclass(frozen=True)
class TrainingConfig:
    steps: int
    seed: int = 42
    batch_size: int = 32
    lr: float = 3e-4
    weight_decay: float = 0.01
    value_weight: float = 1.0
    grad_clip: float = 1.0

    def __post_init__(self):
        if self.steps < 1 or self.batch_size < 1 or self.seed < 0:
            raise ValueError("Invalid training count or seed")
        if any(not math.isfinite(x) for x in (self.lr, self.weight_decay, self.value_weight, self.grad_clip)):
            raise ValueError("Nonfinite training config")
        if self.lr <= 0 or self.weight_decay < 0 or self.value_weight <= 0 or self.grad_clip <= 0:
            raise ValueError("Invalid optimizer settings")


def dataset_digest(examples):
    h = sha256()
    for sample in examples:
        h.update(json.dumps(asdict(sample), sort_keys=True, separators=(",", ":"), allow_nan=False).encode())
        h.update(b"\n")
    return h.hexdigest()


class EpochSampler:
    """Same sample order for every architecture with the same seed and dataset."""
    def __init__(self, n, batch_size, seed):
        if n < 1 or batch_size < 1 or seed < 0:
            raise ValueError("Invalid sampling configuration")
        self.n, self.batch_size, self.seed = n, batch_size, seed
        self._epoch = -1
        self._order = None

    def batch(self, step):
        if step < 0:
            raise ValueError("Negative step")
        start = step * self.batch_size
        result = []
        while len(result) < self.batch_size:
            epoch, offset = divmod(start, self.n)
            if epoch != self._epoch:
                generator = torch.Generator().manual_seed(self.seed + epoch)
                self._order = torch.randperm(self.n, generator=generator).tolist()
                self._epoch = epoch
            count = min(self.n - offset, self.batch_size - len(result))
            result.extend(self._order[offset:offset + count])
            start += count
        return tuple(result)


def supervised_loss(adapter, examples, context):
    batch, actions = adapter.encode_batch(tuple(e.position for e in examples), context)
    logits, values = adapter.forward_batch(batch)
    if len(actions) != len(examples) or logits.ndim != 2 or logits.shape[0] != len(examples) or values.shape != (len(examples), 1):
        raise ValueError("Invalid training batch shape")
    target_ids = []
    for i, (e, row) in enumerate(zip(examples, actions)):
        if len(row) > logits.shape[1] or len(set(row)) != len(row) or not row:
            raise ValueError("Invalid action alignment")
        if not torch.isfinite(logits[i, :len(row)]).all():
            raise ValueError("Nonfinite legal logits")
        if not torch.isneginf(logits[i, len(row):]).all():
            raise ValueError("Padding must be masked")
        target_ids.append(row.index(e.target_action))
    if not torch.isfinite(values).all() or (values.abs() > 1).any():
        raise ValueError("Invalid value output")
    labels = torch.tensor(target_ids, dtype=torch.long, device=logits.device)
    target_values = torch.tensor([e.target_value for e in examples], dtype=values.dtype,
                                 device=values.device).unsqueeze(1)
    return F.cross_entropy(logits, labels), F.mse_loss(values, target_values), logits, labels


class Trainer:
    """Step-based trainer; callers seed model construction before initialization."""
    def __init__(self, adapter: TrainableAdapter, examples: tuple[TrainingExample, ...],
                 config: TrainingConfig, context: EvaluationContext, run_id: str):
        if not run_id or not examples or context.intervention_id != "none":
            raise ValueError("Training requires identified data and clean context")
        if adapter.device != "cpu" or any(p.device.type != "cpu" for p in adapter.model.parameters()):
            raise ValueError("Reference trainer is CPU-only")
        if len(set(e.sample_id for e in examples)) != len(examples):
            raise ValueError("Duplicate sample IDs")
        for e in examples:
            e.validate()
        self.adapter, self.examples, self.config, self.context = adapter, examples, config, context
        self.identity = {"run_id": run_id, "adapter": adapter.identity,
                         "data_sha256": dataset_digest(examples),
                         "config": asdict(config), "context": asdict(context),
                         "torch_version": str(torch.__version__),
                         "threads": torch.get_num_threads()}
        self.sampler = EpochSampler(len(examples), config.batch_size, config.seed)
        self.optimizer = torch.optim.AdamW(adapter.model.parameters(), lr=config.lr,
                                           weight_decay=config.weight_decay)
        self.step = 0
        self.rng_state = torch.Generator().manual_seed(config.seed).get_state()

    def train_until(self, stop, on_step=None):
        if not self.step <= stop <= self.config.steps:
            raise ValueError("Invalid training boundary")
        # Keep the trainer's RNG isolated from other callers and model initialization.
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(self.rng_state)
            self.adapter.model.train()
            while self.step < stop:
                indices = self.sampler.batch(self.step)
                rows = tuple(self.examples[i] for i in indices)
                self.optimizer.zero_grad(set_to_none=True)
                policy, value, logits, labels = supervised_loss(self.adapter, rows, self.context)
                loss = policy + self.config.value_weight * value
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite training loss")
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(self.adapter.model.parameters(),
                    self.config.grad_clip, error_if_nonfinite=True)
                self.optimizer.step()
                if not all(torch.isfinite(p).all() for p in self.adapter.model.parameters()):
                    raise FloatingPointError("Nonfinite updated parameter")
                self.step += 1
                self.rng_state = torch.get_rng_state().clone()
                if on_step is not None:
                    record = {"step": self.step, "sample_ids": [e.sample_id for e in rows],
                              "loss": float(loss.detach()), "policy_nll": float(policy.detach()),
                              "value_mse": float(value.detach()), "grad_norm": float(norm),
                              "accuracy": float((logits.argmax(1) == labels).float().mean())}
                    # A callback may evaluate or save, but must not alter training randomness.
                    with torch.random.fork_rng(devices=[]):
                        on_step(record)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"schema_version": 1, "identity": self.identity, "step": self.step,
                   "model": self.adapter.model.state_dict(), "optimizer": self.optimizer.state_dict(),
                   "rng": self.rng_state}
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".checkpoint-")
        os.close(fd)
        try:
            with open(tmp, "wb") as handle:
                torch.save(payload, handle)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)

    def restore(self, path):
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload["schema_version"] != 1 or payload["identity"] != self.identity:
            raise ValueError("Checkpoint identity mismatch")
        if not 0 <= payload["step"] <= self.config.steps:
            raise ValueError("Invalid checkpoint step")
        self.adapter.model.load_state_dict(payload["model"], strict=True)
        self.optimizer.load_state_dict(payload["optimizer"])
        self.step = payload["step"]
        self.rng_state = payload["rng"].clone()
