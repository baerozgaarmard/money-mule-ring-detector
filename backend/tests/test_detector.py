"""Tests for detector.py and synthetic.py. Run: python -m pytest -q"""
import sys
from datetime import datetime, timedelta

sys.path.insert(0, __file__.rsplit("/", 2)[0])

from detector import Transaction, detect_rings, parse_csv  # noqa: E402
from synthetic import generate, generate_clean  # noqa: E402

T0 = datetime(2026, 1, 1, 9, 0, 0)


def tx(src, dst, amount=100.0, hours=0):
    return Transaction(src, dst, amount, T0 + timedelta(hours=hours))


def test_cycle_detected():
    # A -> B -> C -> D -> A, money returns to origin.
    txns = [tx("A", "B", 1000, 0), tx("B", "C", 970, 5), tx("C", "D", 940, 10), tx("D", "A", 910, 15)]
    rings = detect_rings(txns)
    assert len(rings) == 1
    assert rings[0].members == ["A", "B", "C", "D"]
    assert rings[0].score >= 40
    assert any("cycle" in s for s in rings[0].signals)
    assert rings[0].txn_count == 4


def test_clean_control_scores_low():
    # Ordinary chain, no cycle, no mule, no funnel: must not be flagged.
    txns = [tx("A", "B", 100, 0), tx("B", "C", 90, 30), tx("C", "D", 80, 60)]
    assert detect_rings(txns) == []


def test_fan_in_out_mule():
    # M funnels 4 sources out to 4 receivers within hours.
    txns = []
    for i in range(4):
        txns.append(tx(f"S{i}", "M", 500, i))
    for i in range(4):
        txns.append(tx("M", f"R{i}", 480, 6 + i))
    rings = detect_rings(txns)
    assert len(rings) == 1
    assert "M" in rings[0].members
    assert any("mule" in s for s in rings[0].signals)


def test_funnel_collector():
    # 5 sources -> 1 collector inside a day, collector sends nowhere.
    txns = [tx(f"S{i}", "C", 800, i) for i in range(5)]
    rings = detect_rings(txns)
    assert len(rings) == 1
    assert any("funnel" in s for s in rings[0].signals)


def test_synthetic_both_planted_rings_found():
    csv_text, planted = generate(seed=42)
    txns, errors = parse_csv(csv_text)
    assert errors == []
    rings = detect_rings(txns)
    found = [set(r.members) for r in rings]
    for want in planted:
        assert any(want <= f for f in found), f"planted ring {sorted(want)} not found; got {found}"
    # No ring may include background accounts (no false-positive members).
    assert all(f <= (planted[0] | planted[1]) for f in found)


def test_synthetic_clean_control_no_rings():
    txns, errors = parse_csv(generate_clean(seed=7))
    assert errors == []
    assert detect_rings(txns) == []


def test_csv_validation_reports_bad_rows():
    bad = (
        "from,to,amount,timestamp\n"
        "A,B,100,2026-01-01T09:00:00\n"      # good
        "A,,100,2026-01-01T09:00:00\n"       # blank to
        "A,A,100,2026-01-01T09:00:00\n"      # self-transfer
        "A,B,abc,2026-01-01T09:00:00\n"      # bad amount
        "A,B,-5,2026-01-01T09:00:00\n"       # negative amount
        "A,B,100,not-a-date\n"               # bad timestamp
    )
    txns, errors = parse_csv(bad)
    assert len(txns) == 1
    assert len(errors) == 5
    assert all(f"line {n}" in e for n, e in zip([3, 4, 5, 6, 7], errors))


def test_csv_missing_column():
    txns, errors = parse_csv("from,to,amount\nA,B,100\n")
    assert txns == []
    assert errors == ["missing column(s): timestamp"]


def test_empty_dataset_no_rings():
    assert detect_rings([]) == []
