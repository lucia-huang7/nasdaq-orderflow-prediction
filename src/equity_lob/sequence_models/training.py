"""Class-weighted losses, scalar temperature calibration, atomic checkpoints and a resumable training loop."""

from __future__ import annotations

import json
import os
import random
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

CHECKPOINT_FIELDS = frozenset({"model", "optimizer", "scheduler", "scaler", "epoch", "best", "patience", "rng", "meta", "completed"})


class FocalLoss(nn.Module):
    def __init__(self, weight: torch.Tensor | None = None, gamma: float = 2.0) -> None:
        super().__init__()
        self.weight = weight
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce = nn.functional.cross_entropy(logits, target, weight=self.weight, reduction="none")
        return (((1 - torch.exp(-ce)) ** self.gamma) * ce).mean()


def make_loss(name: str, weights: torch.Tensor) -> nn.Module:
    if name == "weighted_cross_entropy":
        return nn.CrossEntropyLoss(weight=weights)
    if name == "focal_loss_gamma_2":
        return FocalLoss(weights, 2.0)
    raise ValueError(f"unknown loss: {name}")


class ScalarTemperature:
    def __init__(self) -> None:
        self.temperature = 1.0

    def fit(self, logits: np.ndarray, labels: np.ndarray) -> ScalarTemperature:
        z = torch.tensor(logits, dtype=torch.float64)
        y = torch.tensor(labels, dtype=torch.long)
        raw = torch.tensor(0.0, requires_grad=True, dtype=torch.float64)
        optimizer = torch.optim.LBFGS([raw], max_iter=50)

        def closure() -> torch.Tensor:
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(z / torch.exp(raw), y)
            loss.backward()
            return loss

        optimizer.step(closure)
        self.temperature = float(torch.exp(raw.detach()).clamp(0.2, 5.0))
        return self

    def transform(self, logits: np.ndarray) -> np.ndarray:
        return torch.softmax(torch.as_tensor(logits) / self.temperature, -1).numpy()


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def save_checkpoint(path: Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".")
    os.close(fd)
    try:
        torch.save(payload, tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def load_checkpoint(path: Path, expected: dict | None = None, allow_completed: bool = False) -> dict:
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as error:
        raise ValueError(f"corrupt checkpoint: {error}") from error
    missing = CHECKPOINT_FIELDS - payload.keys()
    if missing:
        raise ValueError(f"missing checkpoint fields: {sorted(missing)}")
    if payload["completed"] and not allow_completed:
        raise RuntimeError("completed run cannot resume")
    for key, value in (expected or {}).items():
        if payload["meta"].get(key) != value:
            raise ValueError(f"checkpoint {key} mismatch")
    return payload


def _forward(model: nn.Module, batch, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    book, flow, y = (t.to(device) for t in batch[:3])
    logits = model(book, flow) if flow.shape[1] else model(book)
    return logits, y


def train(
    model: nn.Module,
    train_loader,
    stop_loader,
    output: Path,
    meta: dict,
    loss_name: str,
    weights: torch.Tensor,
    device: str = "cpu",
    epochs: int = 3,
    patience: int = 2,
    accumulation: int = 1,
    clip: float = 1.0,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    resume: Path | None = None,
    interrupt_after: int | None = None,
) -> list[dict]:
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, max(epochs, 1))
    use_amp = str(device).startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    start, best, stale = 0, float("inf"), 0
    if resume:
        state = load_checkpoint(resume, expected={"task_id": meta["task_id"]})
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start, best, stale = state["epoch"] + 1, state["best"], state["patience"]
    criterion = make_loss(loss_name, weights.to(device))
    history = []
    for epoch in range(start, epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total = 0.0
        for step, batch in enumerate(train_loader):
            with torch.autocast(device_type="cuda", enabled=use_amp):
                logits, y = _forward(model, batch, device)
                loss = criterion(logits, y) / accumulation
            scaler.scale(loss).backward()
            total += float(loss.detach()) * accumulation
            if (step + 1) % accumulation == 0 or step + 1 == len(train_loader):
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
        model.eval()
        with torch.no_grad():
            validation = float(np.mean([float(criterion(*_forward(model, batch, device))) for batch in stop_loader]))
        improved = validation < best
        best = min(best, validation)
        stale = 0 if improved else stale + 1
        scheduler.step()
        record = {"epoch": epoch, "train_loss": total / max(len(train_loader), 1), "val_loss": validation, "time_ns": time.time_ns()}
        history.append(record)
        payload = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": epoch,
            "best": best,
            "patience": stale,
            "rng": {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()},
            "meta": meta,
            "completed": False,
        }
        save_checkpoint(output / "last.pt", payload)
        if improved:
            save_checkpoint(output / "best.pt", payload)
        with (output / "history.jsonl").open("a") as handle:
            handle.write(json.dumps(record) + "\n")
        if interrupt_after is not None and epoch == interrupt_after:
            raise KeyboardInterrupt
        if stale >= patience:
            break
    final = load_checkpoint(output / "last.pt", allow_completed=True)
    final["completed"] = True
    save_checkpoint(output / "last.pt", final)
    return history
