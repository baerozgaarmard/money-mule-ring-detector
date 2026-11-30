"""Experimental GNN scorer (PyTorch Geometric). NOT the primary detector.

A 2-layer GCN scores each account's probability of being part of a mule
ring, from per-node features: distinct in/out degree, total in/out flow,
transaction count, and 24h burst count (all log-scaled).

Training needs labels, which only exist for the SYNTHETIC dataset (planted
rings are ground truth). On user uploads there are no labels, so the model
trained on synthetic data is applied as-is and its scores are labelled
EXPERIMENTAL in the UI. The NetworkX detector in detector.py is the
authoritative result; GNN scores never create or suppress a ring.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv

torch.manual_seed(42)


def _features(txns, nodes):
    """Per-node feature matrix (6 features, log-scaled, z-normalised)."""
    idx = {n: i for i, n in enumerate(nodes)}
    in_deg = [0] * len(nodes)
    out_deg = [0] * len(nodes)
    in_flow = [0.0] * len(nodes)
    out_flow = [0.0] * len(nodes)
    n_txn = [0] * len(nodes)
    burst = [0] * len(nodes)
    from collections import defaultdict

    in_times: dict[str, list] = defaultdict(list)
    out_times: dict[str, list] = defaultdict(list)
    in_senders: dict[str, set] = defaultdict(set)
    out_receivers: dict[str, set] = defaultdict(set)
    for t in txns:
        i, j = idx[t.src], idx[t.dst]
        in_senders[t.dst].add(t.src)
        out_receivers[t.src].add(t.dst)
        in_flow[j] += t.amount
        out_flow[i] += t.amount
        n_txn[i] += 1
        n_txn[j] += 1
        in_times[t.dst].append(t.ts)
        out_times[t.src].append(t.ts)
    for n in nodes:
        in_deg[idx[n]] = len(in_senders[n])
        out_deg[idx[n]] = len(out_receivers[n])
    # burst: max txns through the node inside any 24h window
    from datetime import timedelta

    for n in nodes:
        times = sorted(in_times[n] + out_times[n])
        best = 0
        k = 0
        for a, t in enumerate(times):
            while (t - times[k]).total_seconds() > 24 * 3600:
                k += 1
            best = max(best, a - k + 1)
        burst[idx[n]] = best
    raw = torch.tensor(
        [
            [math.log1p(in_deg[i]), math.log1p(out_deg[i]), math.log1p(in_flow[i]),
             math.log1p(out_flow[i]), math.log1p(n_txn[i]), math.log1p(burst[i])]
            for i in range(len(nodes))
        ],
        dtype=torch.float,
    )
    return (raw - raw.mean(dim=0)) / (raw.std(dim=0) + 1e-6)


def _build_data(txns):
    nodes = sorted({t.src for t in txns} | {t.dst for t in txns})
    idx = {n: i for i, n in enumerate(nodes)}
    edge_index = torch.tensor(
        [[idx[t.src] for t in txns], [idx[t.dst] for t in txns]], dtype=torch.long
    )
    return nodes, Data(x=_features(txns, nodes), edge_index=edge_index)


class _GCN(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = GCNConv(6, 16)
        self.conv2 = GCNConv(16, 1)

    def forward(self, data):
        x = F.relu(self.conv1(data.x, data.edge_index))
        x = F.dropout(x, p=0.5, training=self.training)
        return self.conv2(x, data.edge_index).squeeze(1)


def train(txns, positive_nodes: set[str], epochs: int = 200) -> dict:
    """Train on the current dataset. `positive_nodes` = planted ring members
    (synthetic ground truth). Returns {node: probability} for all nodes."""
    nodes, data = _build_data(txns)
    y = torch.tensor([1.0 if n in positive_nodes else 0.0 for n in nodes])
    model = _GCN()
    opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        out = model(data)
        loss = F.binary_cross_entropy_with_logits(out, y)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(data)).tolist()
    return {n: round(float(p), 3) for n, p in zip(nodes, probs)}
