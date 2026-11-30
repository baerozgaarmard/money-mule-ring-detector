"""SYNTHETIC transaction generator (seeded, labelled, for demo/testing only).

Plants two fraud patterns into otherwise ordinary traffic:
  ring A (cycle): 5 accounts pass the same money around and back to the
    origin within 48h, amounts shrinking slightly each hop (a "fee" cut).
  ring B (fan-in/fan-out mule): 10 source accounts send to 2 mule accounts,
    which forward everything to 1 collector within 24h.

`generate_clean` returns background traffic only — the detector must report
no rings on it. Ground truth (planted member sets) is returned alongside
the CSV so an end-to-end check can count hits vs misses without guessing.
"""
from __future__ import annotations

import csv
import io
import random
from datetime import datetime, timedelta

from detector import Transaction

BASE = datetime(2026, 1, 5, 9, 0, 0)


def _background(rng: random.Random, n_accounts: int, n_txns: int) -> list[Transaction]:
    accounts = [f"ACC-{1000 + i}" for i in range(n_accounts)]
    out: list[Transaction] = []
    for _ in range(n_txns):
        src, dst = rng.sample(accounts, 2)
        out.append(
            Transaction(
                src,
                dst,
                round(rng.uniform(20, 900), 2),
                BASE + timedelta(minutes=rng.randrange(0, 30 * 24 * 60)),
            )
        )
    return out


def generate(seed: int = 42) -> tuple[str, list[set[str]]]:
    """Returns (csv_text, planted_rings). All rows are labelled SYNTHETIC
    by the caller (the API tags the dataset, the UI shows the badge)."""
    rng = random.Random(seed)
    txns = _background(rng, n_accounts=60, n_txns=400)

    # Ring A: 5-account cycle, money returns to origin in ~40h.
    ring_a = [f"RING-A-{i}" for i in range(1, 6)]
    amount = 5000.0
    t = BASE + timedelta(days=10)
    for i in range(5):
        txns.append(Transaction(ring_a[i], ring_a[(i + 1) % 5], round(amount, 2), t))
        amount *= 0.97  # mule "fee" each hop
        t += timedelta(hours=10)

    # Ring B: 10 sources -> 2 mules (5 senders each) -> 1 collector,
    # all inside 20h.
    sources = [f"SRC-B-{i}" for i in range(1, 11)]
    mules = ["MULE-B-1", "MULE-B-2"]
    t0 = BASE + timedelta(days=18)
    for i, s in enumerate(sources):
        txns.append(Transaction(s, mules[i % 2], round(rng.uniform(800, 1500), 2), t0 + timedelta(hours=i)))
    for j, m in enumerate(mules):
        txns.append(Transaction(m, "COLL-B-1", 5200.0, t0 + timedelta(hours=12 + j)))

    txns.sort(key=lambda x: x.ts)
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["from", "to", "amount", "timestamp"])
    for tx in txns:
        w.writerow([tx.src, tx.dst, f"{tx.amount:.2f}", tx.ts.isoformat()])
    return buf.getvalue(), [set(ring_a), set(sources) | set(mules) | {"COLL-B-1"}]


def generate_clean(seed: int = 7) -> str:
    """Background traffic only — no planted rings. Control dataset."""
    rng = random.Random(seed)
    txns = _background(rng, n_accounts=60, n_txns=400)
    txns.sort(key=lambda x: x.ts)
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["from", "to", "amount", "timestamp"])
    for tx in txns:
        w.writerow([tx.src, tx.dst, f"{tx.amount:.2f}", tx.ts.isoformat()])
    return buf.getvalue()
