"""Resumable walk-forward training and calibrated inference for the sequence-model task matrix."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import ConcatDataset, DataLoader

from equity_lob.config import CONFIG, SYMBOLS, path, run_dir
from equity_lob.sequence_models.data import PartitionDataset
from equity_lob.sequence_models.models import build_model, uses_flow
from equity_lob.sequence_models.training import ScalarTemperature, load_checkpoint, seed_all, train
from equity_lob.storage import read_json, write_json

SETTINGS = CONFIG["sequence_models"]
EARLY_STOP_ROLE, CALIBRATION_ROLE, VALIDATION_ROLE = 0, 1, 2


@dataclass(frozen=True)
class Task:
    family: str
    loss: str
    fold: int
    base_train: tuple[str, ...]
    control: str

    @property
    def task_id(self) -> str:
        return f"{self.family}__{self.loss}__fold{self.fold}"


def task_matrix() -> list[Task]:
    return [
        Task(family, loss, i, tuple(fold["base_train"]), fold["control"])
        for family in SETTINGS["families"]
        for loss in SETTINGS["losses"]
        for i, fold in enumerate(SETTINGS["folds"], 1)
    ]


def output_dir() -> Path:
    return run_dir() / "sequence"


def _dataset(dates: list[str], normalization: dict, include_flow: bool, role: int | None = None) -> ConcatDataset:
    root = path("sequence_shards")
    return ConcatDataset(
        [PartitionDataset(root, d, s, normalization, role=role, include_flow=include_flow) for d in dates for s in SYMBOLS]
    )


def _class_weights(dataset: ConcatDataset) -> torch.Tensor:
    labels = np.concatenate([part.ep.label.to_numpy("int64") for part in dataset.datasets])
    counts = np.bincount(labels, minlength=3)
    return torch.tensor(len(labels) / (3 * np.maximum(counts, 1)), dtype=torch.float32)


def _infer(model: torch.nn.Module, dataset: ConcatDataset, include_flow: bool, device: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    logits, labels, row_ids = [], [], []
    loader = DataLoader(dataset, shuffle=False, batch_size=SETTINGS["batch_size"], num_workers=SETTINGS["num_workers"])
    with torch.no_grad():
        for batch in loader:
            book, flow, y = batch[:3]
            z = model(book.to(device), flow.to(device)) if include_flow else model(book.to(device))
            logits.append(z.cpu().numpy())
            labels.append(y.numpy())
            row_ids.extend(batch[3])
    return np.concatenate(logits), np.concatenate(labels), row_ids


def run_task(task: Task, device: str) -> dict:
    run_dir = output_dir() / task.task_id
    manifest_path = run_dir / "run_manifest.json"
    if manifest_path.exists():
        return read_json(manifest_path)
    shards = path("sequence_shards")
    normalization = read_json(shards / "normalization.json")
    flow_width = len(read_json(shards / "feature_order.json")["flow"])
    include_flow = uses_flow(task.family)
    seed_all(SETTINGS["seed"])
    model = build_model(task.family, flow_width).to(device)

    last = run_dir / "last.pt"
    completed = last.exists() and load_checkpoint(last, allow_completed=True)["completed"]
    if not completed:
        train_set = _dataset(list(task.base_train), normalization, include_flow)
        stop_set = _dataset([task.control], normalization, include_flow, EARLY_STOP_ROLE)
        loader_args = {"batch_size": SETTINGS["batch_size"], "num_workers": SETTINGS["num_workers"]}
        generator = torch.Generator().manual_seed(SETTINGS["seed"])
        train(
            model,
            DataLoader(train_set, shuffle=True, generator=generator, **loader_args),
            DataLoader(stop_set, shuffle=False, **loader_args),
            run_dir,
            {"task_id": task.task_id, "seed": SETTINGS["seed"]},
            task.loss,
            _class_weights(train_set),
            device=device,
            epochs=SETTINGS["epochs"],
            patience=SETTINGS["patience"],
            accumulation=SETTINGS["gradient_accumulation"],
            clip=SETTINGS["gradient_clip"],
            learning_rate=SETTINGS["learning_rate"],
            weight_decay=SETTINGS["weight_decay"],
            resume=last if last.exists() else None,
        )

    if not (run_dir / "best.pt").exists():
        raise RuntimeError(f"{task.task_id} never produced a finite early-stopping loss")
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device, weights_only=False)["model"])
    model.eval()
    calibration_logits, calibration_y, _ = _infer(
        model, _dataset([task.control], normalization, include_flow, CALIBRATION_ROLE), include_flow, device
    )
    logits, y, row_ids = _infer(model, _dataset([task.control], normalization, include_flow, VALIDATION_ROLE), include_flow, device)
    t = ScalarTemperature().fit(calibration_logits, calibration_y).temperature
    raw = torch.softmax(torch.tensor(logits), -1).numpy()
    scaled = torch.softmax(torch.tensor(logits) / t, -1).numpy()
    predictions = {"row_id": row_ids, "y": y}
    for prefix, values in (("p", raw), ("pt", scaled)):
        for j, cls in enumerate(("down", "stationary", "up")):
            predictions[f"{prefix}_{cls}"] = values[:, j]
    pd.DataFrame(predictions).to_parquet(run_dir / "validation_predictions.parquet", index=False)
    np.savez_compressed(
        run_dir / "raw_logits.npz",
        calibration_logits=calibration_logits,
        calibration_y=calibration_y,
        validation_logits=logits,
        validation_y=y,
    )
    manifest = {"task_id": task.task_id, "temperature": t, "prediction_rows": int(len(y))}
    write_json(manifest_path, manifest)
    return manifest


def run(device: str = "cuda", only: list[str] | None = None) -> list[dict]:
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    results = []
    for task in task_matrix():
        if only and task.task_id not in only:
            continue
        print("sequence task", task.task_id, flush=True)
        results.append(run_task(task, device))
    return results
