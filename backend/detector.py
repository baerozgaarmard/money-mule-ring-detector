"""Money-mule ring detection on a transaction graph (NetworkX).

Pure functions: no web framework, no database, no GPU. Every detector
returns its evidence (the actual transactions) so a human can verify a flag
instead of trusting a score.

Signals, each 0..1 unless noted:
  fan_in_out  - a "mule" node: many distinct senders AND many distinct
                receivers, money in then out quickly (median dwell < 24h).
  cycle       - money returns to its origin (simple directed cycle, len<=6).
  velocity    - burst: >=10 transactions through one node inside 24h.
  flow        - ring's total flow vs the dataset median ring flow (log scale).

Ring score = min(100, sum of points). Points:
  cycle     45 - money returns to its origin (simple directed cycle, len<=6).
  fan       40 - a "mule" node: >=4 distinct senders AND >=4 distinct
            receivers, money in then out quickly (median dwell < 24h).
  funnel    45 - a "collector" node: >=5 distinct senders, <=2 distinct
            receivers, all inbound inside 48h (many sources, one sink).
  velocity  20 - burst: >=10 transactions through one node inside 24h.
  flow      10 - ring's total flow vs the dataset median component flow
            (log scale).

A ring is reported only when score >= 40. Rings are weakly-connected
components of size 3..20. Components larger than 20 nodes are NOT scored:
in ordinary traffic most accounts link into one giant component, and
scoring that whole component would flag innocent accounts. That is a real
limit, not a tuning choice (see `shortcut:` in detect_rings).
"""
from __future__ import annotations

import csv
import io
import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import networkx as nx

MIN_RING_SIZE = 3
MAX_RING_SIZE = 20
MAX_CYCLE_LEN = 6
SCORE_THRESHOLD = 40
VELOCITY_WINDOW = timedelta(hours=24)
VELOCITY_MIN_TXNS = 10
DWELL_LIMIT = timedelta(hours=24)
FUNNEL_WINDOW = timedelta(hours=48)

PTS_CYCLE = 45
PTS_FAN = 40
PTS_FUNNEL = 45
PTS_VELOCITY = 20
PTS_FLOW = 10


@dataclass(frozen=True)
class Transaction:
    src: str
    dst: str
    amount: float
    ts: datetime


@dataclass
class Ring:
    id: int
    members: list[str]
    total_flow: float
    txn_count: int
    score: int
    signals: list[str]
    evidence: list[Transaction] = field(default_factory=list)


# ---------------------------------------------------------------- CSV input
REQUIRED_COLUMNS = ("from", "to", "amount", "timestamp")


def parse_csv(text: str) -> tuple[list[Transaction], list[str]]:
    """Strict parse. Returns (valid transactions, per-row error strings).

    A row is rejected (never silently fixed) when: a required column is
    missing, from/to is blank, from == to, amount is not a positive number,
    or timestamp is not ISO-8601. Errors name the CSV line number.
    """
    errors: list[str] = []
    txns: list[Transaction] = []
    reader = csv.DictReader(io.StringIO(text))
    if reader.fieldnames is None:
        return [], ["empty file: no header row"]
    missing = [c for c in REQUIRED_COLUMNS if c not in reader.fieldnames]
    if missing:
        return [], [f"missing column(s): {', '.join(missing)}"]
    for line_no, row in enumerate(reader, start=2):
        src = (row.get("from") or "").strip()
        dst = (row.get("to") or "").strip()
        if not src or not dst:
            errors.append(f"line {line_no}: blank from/to")
            continue
        if src == dst:
            errors.append(f"line {line_no}: from == to (self-transfer)")
            continue
        try:
            amount = float((row.get("amount") or "").strip())
            if not math.isfinite(amount) or amount <= 0:
                raise ValueError
        except ValueError:
            errors.append(f"line {line_no}: amount is not a positive number")
            continue
        try:
            ts = datetime.fromisoformat((row.get("timestamp") or "").strip())
        except ValueError:
            errors.append(f"line {line_no}: timestamp is not ISO-8601")
            continue
        txns.append(Transaction(src, dst, amount, ts))
    return txns, errors


# ------------------------------------------------------------------- graph
def build_graph(txns: list[Transaction]) -> nx.MultiDiGraph:
    g = nx.MultiDiGraph()
    for t in txns:
        g.add_edge(t.src, t.dst, amount=t.amount, ts=t.ts)
    return g


def _median_dwell(g: nx.MultiDiGraph, node: str) -> timedelta | None:
    """Median time between money arriving at `node` and leaving it."""
    ins = sorted(d["ts"] for _, _, d in g.in_edges(node, data=True))
    outs = sorted(d["ts"] for _, _, d in g.out_edges(node, data=True))
    if not ins or not outs:
        return None
    dwells = []
    for t_in in ins:
        later = [t for t in outs if t >= t_in]
        if later:
            dwells.append(later[0] - t_in)
    if not dwells:
        return None
    dwells.sort()
    return dwells[len(dwells) // 2]


def _mule_nodes(g: nx.MultiDiGraph) -> set[str]:
    """Nodes with high distinct fan-in AND fan-out and fast dwell: >=4
    distinct senders, >=4 distinct receivers, median in->out dwell < 24h."""
    out: set[str] = set()
    for node in g.nodes:
        senders = {u for u, _ in g.in_edges(node)}
        receivers = {v for _, v in g.out_edges(node)}
        if len(senders) < 4 or len(receivers) < 4:
            continue
        dwell = _median_dwell(g, node)
        if dwell is None or dwell > DWELL_LIMIT:
            continue
        out.add(node)
    return out


def _funnel_nodes(g: nx.MultiDiGraph) -> set[str]:
    """Collector nodes: >=5 distinct senders, <=2 distinct receivers, all
    inbound transactions inside FUNNEL_WINDOW."""
    out: set[str] = set()
    for node in g.nodes:
        senders = {u for u, _ in g.in_edges(node)}
        receivers = {v for _, v in g.out_edges(node)}
        if len(senders) < 5 or len(receivers) > 2:
            continue
        times = sorted(d["ts"] for _, _, d in g.in_edges(node, data=True))
        if times[-1] - times[0] > FUNNEL_WINDOW:
            continue
        out.add(node)
    return out


def _cycles_in(g: nx.MultiDiGraph, nodes: set[str]) -> list[list[str]]:
    """Simple directed cycles of length 3..MAX_CYCLE_LEN inside `nodes`
    (deterministic order). Only ever called on small components: enumerating
    cycles on a large dense graph is exponential."""
    sub = g.subgraph(nodes)
    seen: set[tuple[str, ...]] = set()
    cycles: list[list[str]] = []
    for c in nx.simple_cycles(sub):
        if len(c) < MIN_RING_SIZE or len(c) > MAX_CYCLE_LEN:
            continue
        key = tuple(sorted(c))
        if key in seen:
            continue
        seen.add(key)
        cycles.append(sorted(c))
    return sorted(cycles)


def _velocity_nodes(g: nx.MultiDiGraph) -> dict[str, float]:
    """Nodes pushing >=VELOCITY_MIN_TXNS through any 24h window."""
    out: dict[str, float] = {}
    for node in g.nodes:
        times = sorted(
            [d["ts"] for _, _, d in g.in_edges(node, data=True)]
            + [d["ts"] for _, _, d in g.out_edges(node, data=True)]
        )
        if len(times) < VELOCITY_MIN_TXNS:
            continue
        j = 0
        for i, t in enumerate(times):
            while times[i] - times[j] > VELOCITY_WINDOW:
                j += 1
            if i - j + 1 >= VELOCITY_MIN_TXNS:
                out[node] = min(1.0, (i - j + 1) / 20.0)
                break
    return out


# -------------------------------------------------------------- detection
def detect_rings(txns: list[Transaction]) -> list[Ring]:
    """Detect rings. One ring per weakly-connected component of size
    3..MAX_RING_SIZE that scores >= SCORE_THRESHOLD.
    # shortcut: components larger than MAX_RING_SIZE are not scored at all;
    # a real laundering network spanning the whole dataset needs community
    # detection (e.g. Louvain) on the giant component instead.
    """
    if not txns:
        return []
    g = build_graph(txns)
    mules = _mule_nodes(g)
    funnels = _funnel_nodes(g)
    velocity = _velocity_nodes(g)

    components = [
        c
        for c in nx.weakly_connected_components(g)
        if MIN_RING_SIZE <= len(c) <= MAX_RING_SIZE
    ]
    if not components:
        return []
    all_flows = sorted(
        sum(d["amount"] for _, _, d in g.subgraph(c).edges(data=True))
        for c in nx.weakly_connected_components(g)
        if len(c) >= MIN_RING_SIZE
    )
    median_flow = all_flows[len(all_flows) // 2] or 1.0

    rings: list[Ring] = []
    for idx, comp in enumerate(sorted(components, key=lambda c: sorted(c))):
        members = sorted(comp)
        sub = g.subgraph(comp)
        flow = sum(d["amount"] for _, _, d in sub.edges(data=True))
        n_txns = sub.number_of_edges()
        comp_mules = [m for m in members if m in mules]
        comp_funnels = [m for m in members if m in funnels]
        comp_cycles = _cycles_in(g, comp)
        comp_vel = [m for m in members if m in velocity]

        score = 0
        signals: list[str] = []
        if comp_cycles:
            score += PTS_CYCLE
            signals.append(f"money cycle(s): {' ; '.join(' -> '.join(c) for c in comp_cycles)}")
        if comp_mules:
            score += PTS_FAN
            signals.append(f"fan-in/fan-out mule(s): {', '.join(comp_mules)}")
        if comp_funnels:
            score += PTS_FUNNEL
            signals.append(f"funnel/collector(s): {', '.join(comp_funnels)}")
        if comp_vel:
            score += round(PTS_VELOCITY * max(velocity[m] for m in comp_vel))
            signals.append(f"velocity burst (>= {VELOCITY_MIN_TXNS} txns / 24h): {', '.join(comp_vel)}")
        if flow > median_flow:
            score += round(PTS_FLOW * min(1.0, math.log10(flow / median_flow + 1) / 2.0))
            signals.append(f"flow {flow:,.0f} vs median component flow {median_flow:,.0f}")
        score = min(100, score)
        if score < SCORE_THRESHOLD:
            continue
        evidence = sorted(
            (t for t in txns if t.src in comp and t.dst in comp), key=lambda t: t.ts
        )
        rings.append(
            Ring(
                id=idx + 1,
                members=members,
                total_flow=round(flow, 2),
                txn_count=n_txns,
                score=score,
                signals=signals,
                evidence=evidence,
            )
        )
    return sorted(rings, key=lambda r: -r.score)
