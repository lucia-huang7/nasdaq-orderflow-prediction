"""Shape, causality, loss, calibration, checkpoint and resume tests for the sequence models."""

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from torch.utils.data import DataLoader, TensorDataset

from equity_lob.sequence_models.data import BOOK_COLUMNS, book_matrix, split_roles
from equity_lob.sequence_models.models import CausalBlock, build_model
from equity_lob.sequence_models.runner import task_matrix
from equity_lob.sequence_models.training import FocalLoss, ScalarTemperature, load_checkpoint, make_loss, save_checkpoint, seed_all, train


def test_task_matrix_has_twelve_unique_tasks():
    ids = [t.task_id for t in task_matrix()]
    assert len(ids) == len(set(ids)) == 12


def test_control_split_is_ordered_and_exclusive():
    frame = pd.DataFrame(
        {
            "symbol": ["A"] * 10,
            "trading_date": ["d"] * 10,
            "segment_id": [0] * 10,
            "timestamp_ns": range(10),
            "source_message_sequence": range(10),
            "event_index": range(10),
        }
    )
    roles = split_roles(frame)
    assert [int(sum(roles == i)) for i in range(3)] == [3, 2, 5] and list(roles) == sorted(roles)


def test_book_matrix_layout_and_missing_levels():
    row = {c: 0.0 for c in BOOK_COLUMNS}
    for i in range(1, 11):
        row |= {f"bid_price_{i}": 10 - i * 0.01, f"ask_price_{i}": 10 + i * 0.01, f"bid_size_{i}": 100.0, f"ask_size_{i}": 100.0}
    row["ask_price_10"] = np.nan
    norm = {"size_mean": [0.0] * 20, "size_std": [1.0] * 20}
    m = book_matrix(pd.DataFrame([row]), norm)
    assert m.shape == (1, 40) and np.isfinite(m).all()
    assert np.isclose(m[0, 0], -1.0, atol=1e-4) and np.isclose(m[0, 20], 1.0, atol=1e-4) and np.isclose(m[0, 1], np.log1p(100))


def test_model_output_shapes():
    for family in ("deeplob_book", "tcn_book"):
        assert build_model(family)(torch.randn(2, 100, 40)).shape == (2, 3)
    assert build_model("hybrid_deeplob_flow", 270)(torch.randn(2, 100, 40), torch.randn(2, 270)).shape == (2, 3)
    with pytest.raises(TypeError):
        build_model("tcn_book")(torch.randn(1, 100, 40), torch.randn(1, 330))


def test_tcn_block_is_causal():
    block = CausalBlock(2, 3, 3, 2, 0).eval()
    a = torch.randn(1, 2, 12)
    b = a.clone()
    b[:, :, 8:] += 99
    with torch.no_grad():
        assert torch.allclose(block(a)[:, :, :8], block(b)[:, :, :8])


def test_losses_and_temperature():
    z = torch.randn(8, 3)
    y = torch.arange(8) % 3
    for name in ("weighted_cross_entropy", "focal_loss_gamma_2"):
        assert torch.isfinite(make_loss(name, torch.ones(3))(z, y))
    assert FocalLoss(gamma=2).gamma == 2
    logits = np.array([[2.0, 0.0, -1.0], [-1.0, 0.0, 2.0]])
    assert np.allclose(ScalarTemperature().fit(logits, np.array([0, 2])).transform(logits).sum(1), 1)


def test_seeded_models_are_repeatable():
    seed_all(3)
    a = build_model("tcn_book").state_dict()
    seed_all(3)
    b = build_model("tcn_book").state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)


def _payload(meta, completed=False):
    return {
        "model": {},
        "optimizer": {},
        "scheduler": {},
        "scaler": {},
        "epoch": 0,
        "best": 1.0,
        "patience": 0,
        "rng": {},
        "meta": meta,
        "completed": completed,
    }


def test_checkpoint_guards(tmp_path):
    path = tmp_path / "x.pt"
    save_checkpoint(path, _payload({"task_id": "a"}))
    assert load_checkpoint(path)["meta"]["task_id"] == "a"
    with pytest.raises(ValueError):
        load_checkpoint(path, expected={"task_id": "b"})
    save_checkpoint(path, _payload({}, completed=True))
    with pytest.raises(RuntimeError):
        load_checkpoint(path)
    path.write_bytes(b"bad")
    with pytest.raises(ValueError):
        load_checkpoint(path)


def test_interrupt_and_resume(tmp_path):
    seed_all(4)
    loader = DataLoader(TensorDataset(torch.randn(8, 100, 40), torch.empty(8, 0), torch.arange(8) % 3), batch_size=4)
    meta = {"task_id": "t", "seed": 4}
    with pytest.raises(KeyboardInterrupt):
        train(build_model("tcn_book"), loader, loader, tmp_path, meta, "weighted_cross_entropy", torch.ones(3), epochs=2, interrupt_after=0)
    assert (tmp_path / "last.pt").exists()
    history = train(
        build_model("tcn_book"),
        loader,
        loader,
        tmp_path,
        meta,
        "weighted_cross_entropy",
        torch.ones(3),
        epochs=2,
        resume=tmp_path / "last.pt",
    )
    assert [h["epoch"] for h in history] == [1] and load_checkpoint(tmp_path / "last.pt", allow_completed=True)["completed"]
