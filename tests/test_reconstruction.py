"""Parser, visible-book lifecycle, session audit, replay and canonical fingerprint tests."""

import io

import pandas as pd
import pytest
from itch_factory import OPEN_NS, add, cancel, delete, directory, execute, framed, header, replace, symbol, u, write_gzip

from equity_lob.reconstruction.book import LifecycleError, VisibleBook
from equity_lob.reconstruction.fingerprint import compare, encode, fingerprint_parquet, fingerprint_replay
from equity_lob.reconstruction.parser import iter_messages, parse_message
from equity_lob.reconstruction.replay import SelectedReplay, scan, select_universe, write_day
from equity_lob.reconstruction.session import SessionAudit


def parse(body: bytes) -> dict:
    return parse_message(body, sequence=1, offset=0, trading_date="2019-01-30")


def test_parser_fields_and_sequence():
    rows = list(iter_messages(io.BytesIO(framed(add(1), add(2))), "2019-01-30"))
    assert [r["message_sequence"] for r in rows] == [1, 2]
    assert rows[0]["symbol"] == "AAPL" and rows[0]["price"] == 100.0
    assert rows[0]["timestamp_ns"] == 1 and rows[0]["raw_offset"] == 0 and rows[1]["raw_offset"] == 38


def test_parser_unsigned_high_bit_reference():
    assert parse(add(2**63 + 1))["order_reference_number"] == 2**63 + 1


def test_parser_rejects_truncated_unknown_and_wrong_length():
    with pytest.raises(EOFError):
        list(iter_messages(io.BytesIO(b"\x00\x24A"), "x"))
    with pytest.raises(KeyError):
        parse(header("Z"))
    with pytest.raises(ValueError):
        parse(add()[:-1])


def test_management_layouts_and_enums():
    assert parse(header("S") + b"Q")["event_description"] == "start_of_market_hours"
    assert parse(header("H") + symbol("AAPL") + b"H " + b"TEST")["reason"] == "TEST"
    assert parse(header("Y") + symbol("AAPL") + b"1")["reg_sho_action_description"] == "price_test_restriction"
    assert parse(header("L") + b"ABCD" + symbol("AAPL") + b"YNS")["market_participant_state"] == "S"
    assert parse(header("V") + u(1, 8) + u(2, 8) + u(3, 8))["level_1"] == 1e-8
    assert parse(header("W") + b"2")["breached_level_description"] == "level_2"
    assert parse(header("K") + symbol("AAPL") + u(123, 4) + b"A" + u(10_000, 4))["ipo_price"] == 1
    assert parse(header("J") + symbol("AAPL") + b"".join(u(x, 4) for x in (1, 2, 3, 4)))["auction_collar_extension"] == 4
    assert parse(header("h") + symbol("AAPL") + b"QH")["operational_halt_action_description"] == "halted"
    assert parse(header("N") + symbol("AAPL") + b"B")["retail_interest_indicator"] == "B"
    assert parse(header("S") + b"Z")["event_description"] == "UNKNOWN"


def test_lifecycle_partial_cancel_delete():
    book = VisibleBook()
    assert book.apply(parse(add()))
    book.apply(parse(execute(shares=3)))
    book.apply(parse(cancel(shares=2)))
    book.apply(parse(delete()))
    assert not book.orders and book.closed_count == 1


def test_execute_with_price_keeps_limit_price():
    book = VisibleBook()
    book.apply(parse(add()))
    book.apply(parse(header("C") + u(1, 8) + u(2, 4) + u(9, 8) + b"Y" + u(2_000_000, 4)))
    assert book.orders[1].price == 100.0 and book.orders[1].shares == 8


def test_replace_migrates_level():
    book = VisibleBook()
    book.apply(parse(add()))
    book.apply(parse(replace(1, 2, 7, 101.0)))
    assert 1 not in book.orders and book.orders[2].price == 101.0 and book.snapshot("AAPL")["bid_price_1"] == 101.0


def test_lifecycle_violations_raise():
    book = VisibleBook()
    book.apply(parse(add()))
    with pytest.raises(LifecycleError):
        book.apply(parse(add()))
    with pytest.raises(LifecycleError):
        VisibleBook().apply(parse(execute()))
    with pytest.raises(LifecycleError):
        book.apply(parse(cancel(shares=11)))


def test_trades_and_crosses_do_not_mutate_book():
    book = VisibleBook()
    book.apply(parse(add()))
    before = dict(book.orders)
    book.apply(parse(header("P") + u(99, 8) + b"B" + u(1, 4) + symbol("AAPL") + u(1_000_000, 4) + u(8, 8)))
    book.apply(parse(header("Q") + u(1, 8) + symbol("AAPL") + u(1_000_000, 4) + u(8, 8) + b"O"))
    assert book.orders == before and book.trade_count == 2


@pytest.mark.parametrize("ref, shares", [(2, 5), (3, 0)])
def test_rejected_replace_keeps_order_and_depth(ref, shares):
    book = VisibleBook()
    book.apply(parse(add(1)))
    book.apply(parse(add(2, "S", px=101)))
    before = book.snapshot("AAPL")
    with pytest.raises(LifecycleError):
        book.apply(parse(replace(1, ref, shares, 100.25, 2)))
    assert book.snapshot("AAPL") == before
    assert book.orders[1].shares == 10 and book.closed_count == 0


def test_replay_tracks_only_live_selected_references():
    replay = SelectedReplay(["AAPL"])
    rows = [add(1), add(2, name="MSFT"), replace(1, 3, 8, 101, 2), execute(3, 3, 3), delete(3, 4), delete(2, 5)]
    events = list(replay.run(map(parse, rows)))
    assert [msg["message_type"] for msg, _, _ in events] == ["A", "U", "E", "D"]
    assert not replay.book.orders and replay.book.closed_count == 2


def test_snapshot_sorting_depth_and_microprice():
    book = VisibleBook()
    for i in range(12):
        book.apply(parse(add(i + 1, "B", i + 1, px=100 - i)))
    book.apply(parse(add(99, "S", 5, px=101)))
    snap = book.snapshot("AAPL")
    assert snap["bid_price_1"] == 100 and snap["bid_price_10"] == 91 and snap["ask_price_2"] is None
    assert snap["spread"] == 1 and snap["midpoint"] == 100.5
    assert snap["microprice"] == pytest.approx((101 * 1 + 100 * 5) / 6)


@pytest.mark.parametrize("ask, flag", [(100.0, "locked_book"), (99.0, "crossed_book")])
def test_locked_and_crossed_flags(ask, flag):
    book = VisibleBook()
    book.apply(parse(add(1, "B", px=100.0)))
    book.apply(parse(add(2, "S", px=ask)))
    assert book.snapshot("AAPL")[flag]


def test_session_transitions():
    audit = SessionAudit()
    for code in "OSQMEC":
        audit.apply(parse(header("S") + code.encode()))
    assert audit.summary()["system_final"] == "C" and not audit.summary()["invalid_transitions"]
    audit.apply(parse(header("S") + b"O"))
    assert audit.summary()["invalid_transitions"]


def test_canonical_encoding_is_stable_and_integerizes_prices():
    row = {
        "trading_date": "2019-01-30",
        "symbol": "AAPL",
        "segment_id": "REGULAR",
        "event_index": 1,
        "timestamp_ns": 2,
        "source_message_sequence": 3,
        "locked_book": False,
        "crossed_book": False,
    }
    for side in ("bid", "ask"):
        for i in range(1, 11):
            row[f"{side}_price_{i}"] = 100.01 if i == 1 else None
            row[f"{side}_size_{i}"] = 10 if i == 1 else 0
    assert encode(row) == encode(dict(row))
    row["bid_price_1"] = 100.00001
    with pytest.raises(ValueError):
        encode(row)


def _session_file(tmp_path):
    t = OPEN_NS + 1_000
    return write_gzip(
        tmp_path / "day.gz",
        directory("AAPL"),
        directory("MSFT"),
        directory("ETF", classification="Q"),
        add(1, "B", 100, "AAPL", 100.00, OPEN_NS - 5),
        add(2, "S", 100, "AAPL", 100.02, t),
        add(3, "B", 50, "MSFT", 50.00, t),
        add(4, "B", 50, "ETF", 10.00, t),
        execute(1, 40, t + 1),
        replace(2, 5, 70, 100.01, t + 2),
        add(6, "S", 30, "MSFT", 50.05, t + 3),
        cancel(3, 10, t + 4),
        delete(5, t + 5),
        delete(1, t + 6),
        delete(3, t + 7),
        delete(6, t + 8),
        delete(4, t + 9),
    )


def test_single_day_replay_uses_configured_universe_without_reranking(tmp_path, monkeypatch):
    from equity_lob.reconstruction import pipeline

    raw = _session_file(tmp_path)
    monkeypatch.setattr(pipeline, "raw_path", lambda _: raw)
    monkeypatch.setattr(pipeline, "path", lambda name: tmp_path / name)
    monkeypatch.setattr(pipeline, "ensure_raw", lambda _: {"bytes": raw.stat().st_size, "sha256": "test"})
    monkeypatch.setattr(pipeline, "require_free_space", lambda _: None)
    summary = pipeline.run(("2019-08-30",))
    assert summary["l2_rows"] > 0 and summary["days"][0]["date"] == "2019-08-30"
    assert not pipeline._artifact("summary.json").exists() and not pipeline._artifact("universe.json").exists()


def test_scan_universe_and_deterministic_replay(tmp_path):
    raw = _session_file(tmp_path)
    result = scan(raw, "2019-01-30")
    assert result["common_symbols"] == ["AAPL", "MSFT"] and not result["lifecycle_violations"] and result["live_orders_end"] == 0
    universe = select_universe({"2019-01-30": result}, "2019-01-30", 10)
    assert universe["symbols"] == ["MSFT", "AAPL"] and universe["event_counts"]["MSFT"]["2019-01-30"] == 2
    summary = write_day(raw, "2019-01-30", result["sha256"], ["AAPL", "MSFT"], tmp_path / "out")
    top10 = pd.read_parquet(tmp_path / "out" / "top10_l2_mbp.parquet")
    assert summary["top10_rows"] == len(top10) and summary["live_orders_end"] == 0
    assert (top10.timestamp_ns >= OPEN_NS).all() and top10.groupby("symbol").event_index.is_monotonic_increasing.all()
    stored = fingerprint_parquet(tmp_path / "out" / "top10_l2_mbp.parquet")
    replayed = fingerprint_replay(raw, "2019-01-30", result["sha256"], ["AAPL", "MSFT"])
    assert all(compare(stored, replayed).values())
