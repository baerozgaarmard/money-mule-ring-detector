import { useCallback, useEffect, useRef, useState } from "react";
import ForceGraph2D from "react-force-graph-2d";
import { motion, AnimatePresence } from "motion/react";

const api = (path, opts) => fetch(path, opts).then(async (r) => {
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.detail || `request failed (${r.status})`);
  return data;
});

function scoreColor(score) {
  return score >= 70 ? "#e5484d" : score >= 50 ? "#f5a524" : "#e7c65a";
}

export default function App() {
  const [summary, setSummary] = useState(null);
  const [selected, setSelected] = useState(null);
  const [ringDetail, setRingDetail] = useState(null);
  const [gnn, setGnn] = useState(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [graphWidth, setGraphWidth] = useState(760);
  const graphBox = useRef(null);

  useEffect(() => {
    const fit = () => setGraphWidth(Math.min(860, (graphBox.current?.clientWidth || 760) - 32));
    fit();
    window.addEventListener("resize", fit);
    return () => window.removeEventListener("resize", fit);
  }, []);

  const load = useCallback(async (fn, label) => {
    setBusy(true);
    setError("");
    setGnn(null);
    try {
      const data = await fn();
      setSummary(data);
      setSelected(null);
      setRingDetail(null);
    } catch (e) {
      setError(`${label}: ${e.message}`);
    } finally {
      setBusy(false);
    }
  }, []);

  const openRing = useCallback(async (id) => {
    setBusy(true);
    setError("");
    try {
      const data = await api(`/api/rings/${id}`);
      setRingDetail(data);
      setSelected(id);
    } catch (e) {
      setError(`ring detail: ${e.message}`);
    } finally {
      setBusy(false);
    }
  }, []);

  const onUpload = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const form = new FormData();
    form.append("file", file);
    await load(() => api("/api/dataset/upload", { method: "POST", body: form }), "upload");
    e.target.value = "";
  };

  const runGnn = async () => {
    setBusy(true);
    setError("");
    try {
      setGnn(await api("/api/gnn/train", { method: "POST" }));
    } catch (e) {
      setError(`GNN: ${e.message}`);
    } finally {
      setBusy(false);
    }
  };

  const exportNeo4j = async () => {
    setBusy(true);
    setError("");
    try {
      const data = await api("/api/neo4j/export", { method: "POST" });
      setError(`Neo4j export OK: ${data.exported_rings} rings, ${data.exported_transactions} transactions -> ${data.uri}`);
    } catch (e) {
      setError(`Neo4j export: ${e.message}`);
    } finally {
      setBusy(false);
    }
  };

  const graphData = ringDetail
    ? {
        nodes: ringDetail.graph.nodes.map((n) => {
          const inN = new Set(ringDetail.graph.links.filter((l) => l.target === n.id).map((l) => l.source));
          const outN = new Set(ringDetail.graph.links.filter((l) => l.source === n.id).map((l) => l.target));
          const color = inN.size >= 3 && outN.size >= 3 ? "#e5484d" : inN.size >= 3 ? "#f5a524" : "#8b9bb4";
          return { ...n, color, val: 1 + inN.size + outN.size };
        }),
        links: ringDetail.graph.links.map((l) => ({ ...l, label: `$${l.amount.toLocaleString()}` })),
      }
    : { nodes: [], links: [] };

  return (
    <div className="app">
      <header>
        <div>
          <h1>Money Mule Ring Detector</h1>
          <p>Map money moving between accounts as a network — catch whole fraud rings, not single transactions.</p>
        </div>
        {summary?.synthetic && <span className="badge synthetic">SYNTHETIC DATA — demo only, not real cases</span>}
        {summary && !summary.synthetic && <span className="badge upload">USER UPLOAD</span>}
      </header>

      <section className="controls">
        <button disabled={busy} onClick={() => load(() => api("/api/dataset/synthetic", { method: "POST" }), "synthetic")}>
          Load synthetic demo
        </button>
        <button disabled={busy} onClick={() => load(() => api("/api/dataset/clean", { method: "POST" }), "clean control")}>
          Load clean control
        </button>
        <label className="upload-btn">
          Upload transactions CSV
          <input type="file" accept=".csv" onChange={onUpload} hidden />
        </label>
        <button disabled={busy || !summary} onClick={runGnn}>Run GNN scoring (experimental)</button>
        <button disabled={busy || !summary} onClick={exportNeo4j}>Export to Neo4j</button>
      </section>

      {error && <div className="error">{error}</div>}

      {summary && (
        <section className="stats">
          <span><strong>{summary.transactions}</strong> transactions</span>
          <span><strong>{summary.accounts}</strong> accounts</span>
          <span><strong>{summary.rings.length}</strong> rings flagged</span>
          {summary.errors.length > 0 && <span className="warn">⚠ {summary.errors.length} bad row(s) rejected — see below</span>}
        </section>
      )}

      {summary?.errors?.length > 0 && (
        <details className="row-errors">
          <summary>Rejected rows ({summary.errors.length})</summary>
          <ul>{summary.errors.map((e, i) => <li key={i}>{e}</li>)}</ul>
        </details>
      )}

      {gnn && (
        <motion.section className="gnn" initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }}>
          <h2>GNN scores <span className="badge experimental">EXPERIMENTAL — trained on synthetic labels only</span></h2>
          <p>Planted ring members mean probability <strong>{gnn.ring_mean}</strong> vs background <strong>{gnn.background_mean}</strong>.</p>
          <ol>{gnn.top.map((t) => <li key={t.account}>{t.account} — {t.probability}</li>)}</ol>
        </motion.section>
      )}

      <main>
        <section className="rings">
          <h2>Flagged rings</h2>
          {summary && summary.rings.length === 0 && <p className="muted">No rings scored ≥ 40 on this dataset.</p>}
          {!summary && <p className="muted">Load the synthetic demo or upload a CSV to start.</p>}
          <AnimatePresence>
            {summary?.rings.map((r, i) => (
              <motion.button
                key={r.id}
                className={`ring-card ${selected === r.id ? "active" : ""}`}
                initial={{ opacity: 0, y: 12 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ delay: i * 0.06 }}
                onClick={() => openRing(r.id)}
              >
                <div className="ring-head">
                  <span>Ring #{r.id}</span>
                  <span className="score" style={{ color: scoreColor(r.score) }}>{r.score}/100</span>
                </div>
                <div className="score-bar"><div style={{ width: `${r.score}%`, background: scoreColor(r.score) }} /></div>
                <div className="muted">{r.members.length} accounts · {r.txn_count} txns · ${r.total_flow.toLocaleString()} total flow</div>
                <ul>{r.signals.map((s, j) => <li key={j}>{s}</li>)}</ul>
              </motion.button>
            ))}
          </AnimatePresence>
        </section>

        <section className="detail" ref={graphBox}>
          {ringDetail ? (
            <>
              <h2>Ring #{ringDetail.ring.id} — network</h2>
              <p className="muted">Red = fan-in/fan-out mule (≥3 senders and ≥3 receivers) · Orange = funnel/collector · Grey = other member. Drag nodes, scroll to zoom, hover a link for its amount.</p>
              <div className="graph-wrap">
                <ForceGraph2D
                  width={graphWidth}
                  height={460}
                  graphData={graphData}
                  nodeLabel={(n) => n.id}
                  nodeColor={(n) => n.color}
                  nodeVal={(n) => n.val}
                  linkLabel={(l) => `${l.source.id ?? l.source} → ${l.target.id ?? l.target}: $${l.amount.toLocaleString()} · ${l.ts}`}
                  linkDirectionalArrowLength={6}
                  linkDirectionalArrowRelPos={1}
                  cooldownTicks={100}
                />
              </div>
              <h3>Evidence — every transaction in this ring</h3>
              <table>
                <thead><tr><th>From</th><th>To</th><th>Amount</th><th>Timestamp</th></tr></thead>
                <tbody>
                  {ringDetail.evidence.map((t, i) => (
                    <tr key={i}><td>{t.from}</td><td>{t.to}</td><td>${t.amount.toLocaleString()}</td><td>{t.timestamp}</td></tr>
                  ))}
                </tbody>
              </table>
            </>
          ) : (
            <p className="muted">Select a ring to see its network and evidence.</p>
          )}
        </section>
      </main>

      <footer className="muted">
        Detection runs on NetworkX (fan-in/fan-out, money cycles, funnel/collector, velocity, flow). Scores are evidence-backed, never black-box.
        Synthetic data is labelled SYNTHETIC everywhere — never presented as real cases.
      </footer>
    </div>
  );
}
