"""Optional Neo4j export. Only used when NEO4J_URI is set AND the `neo4j`
driver is installed. The detector never needs Neo4j to run.

Export shape: (:Account {id}) nodes, (:Transaction {amount, ts})-style
relationships as [:SENT {amount, ts}] edges, and (:Ring {id, score})
nodes linked [:MEMBER] to their accounts. Idempotent: MERGE everywhere.
"""
from __future__ import annotations

import os

from detector import Ring, Transaction


def is_configured() -> bool:
    return bool(os.environ.get("NEO4J_URI"))


def export_rings(rings: list[Ring], txns: list[Transaction]) -> dict:
    """Push rings + transactions to Neo4j. Raises RuntimeError with a plain
    explanation when the driver is missing or the server is unreachable."""
    try:
        from neo4j import GraphDatabase
    except ImportError as exc:
        raise RuntimeError(
            "neo4j driver not installed — run: pip install neo4j (and set "
            "NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD)"
        ) from exc
    uri = os.environ["NEO4J_URI"]
    user = os.environ.get("NEO4J_USER", "neo4j")
    password = os.environ.get("NEO4J_PASSWORD", "")
    try:
        driver = GraphDatabase.driver(uri, auth=(user, password))
        with driver.session() as session:
            session.run(
                "UNWIND $txns AS t "
                "MERGE (a:Account {id: t.src}) MERGE (b:Account {id: t.dst}) "
                "MERGE (a)-[:SENT {amount: t.amount, ts: t.ts}]->(b)",
                txns=[{"src": t.src, "dst": t.dst, "amount": t.amount, "ts": t.ts.isoformat()} for t in txns],
            )
            for ring in rings:
                session.run(
                    "MERGE (r:Ring {id: $id}) SET r.score = $score "
                    "WITH r UNWIND $members AS m "
                    "MERGE (a:Account {id: m}) MERGE (r)-[:MEMBER]->(a)",
                    id=ring.id, score=ring.score, members=ring.members,
                )
        driver.close()
    except Exception as exc:  # connection/auth errors surface as-is
        raise RuntimeError(f"Neo4j export failed: {exc}") from exc
    return {"exported_rings": len(rings), "exported_transactions": len(txns), "uri": uri}
