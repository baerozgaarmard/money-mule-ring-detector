"""GNN test: the trained GCN must rank planted ring members above
background accounts on the synthetic dataset (mean probability check),
and must run end-to-end without a GPU."""
import sys

sys.path.insert(0, __file__.rsplit("/", 2)[0])

from detector import parse_csv  # noqa: E402
from gnn import train  # noqa: E402
from synthetic import generate  # noqa: E402


def test_gnn_ranks_planted_above_background():
    csv_text, planted = generate(seed=42)
    txns, errors = parse_csv(csv_text)
    assert errors == []
    positives = planted[0] | planted[1]
    scores = train(txns, positives, epochs=200)
    assert len(scores) == 78
    ring_mean = sum(scores[n] for n in positives) / len(positives)
    background = [s for n, s in scores.items() if n not in positives]
    bg_mean = sum(background) / len(background)
    assert ring_mean > bg_mean, f"ring mean {ring_mean:.3f} <= background mean {bg_mean:.3f}"
    assert all(0.0 <= s <= 1.0 for s in scores.values())
