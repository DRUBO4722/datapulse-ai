import csv
import io
import json
import os
import sys
from decimal import Decimal
from pathlib import Path

import psycopg
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field, ValidationError

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.ai.engine import DataPulseAIEngine
from src.ingestion.pipeline import ProductContract

load_dotenv()

app = FastAPI(
    title="DataPulse AI — Enterprise SQL & Hybrid RAG Platform",
    description="Production-grade Data Engineering, Self-Service Ingestion, Text-to-SQL with AST Guardrails, and pgvector Knowledge Retrieval",
    version="1.1.0",
)

engine = DataPulseAIEngine()


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=500)
    workspace_id: int = Field(default=1, ge=1)


@app.get("/api/metrics")
def get_warehouse_metrics():
    with psycopg.connect(engine.conn_str) as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT
                    COUNT(*) FILTER (WHERE order_status = 'completed') AS completed_orders,
                    COALESCE(ROUND(SUM(total_amount) FILTER (WHERE order_status = 'completed'), 2), 0) AS total_revenue
                FROM orders;
            """)
            orders_row = cur.fetchone()

            cur.execute("SELECT COUNT(*) FROM customers;")
            total_customers = cur.fetchone()[0]

            cur.execute("SELECT COUNT(*) FILTER (WHERE guardrail_passed = FALSE) FROM ai_query_audit_logs;")
            blocked_attacks = cur.fetchone()[0]

    return {
        "completed_orders": orders_row[0],
        "total_revenue": float(orders_row[1]),
        "total_customers": total_customers,
        "blocked_sql_attacks": blocked_attacks,
    }


@app.post("/api/query")
def run_ai_query(payload: QueryRequest):
    try:
        return engine.ask(question=payload.question, workspace_id=payload.workspace_id)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/ingest/products-csv")
async def ingest_products_csv(file: UploadFile = File(...), workspace_id: int = Form(default=1)):
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a valid .csv file.")

    raw_bytes = await file.read()
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise HTTPException(status_code=400, detail="CSV file must be UTF-8 encoded.") from exc

    reader = csv.DictReader(io.StringIO(text))
    required_cols = {"sku", "product_name", "category", "unit_cost", "unit_price", "stock_quantity"}
    if not reader.fieldnames or not required_cols.issubset({c.strip() for c in reader.fieldnames}):
        raise HTTPException(
            status_code=400,
            detail=f"CSV missing required columns. Expected: {sorted(required_cols)}",
        )

    valid_rows = []
    quarantined = []

    for idx, row in enumerate(reader, start=2):
        cleaned = {k.strip(): (v.strip() if isinstance(v, str) else v) for k, v in row.items() if k}
        try:
            contract = ProductContract(
                sku=cleaned["sku"],
                product_name=cleaned["product_name"],
                category=cleaned["category"],
                unit_cost=Decimal(cleaned["unit_cost"]),
                unit_price=Decimal(cleaned["unit_price"]),
                stock_quantity=int(cleaned["stock_quantity"]),
            )
            valid_rows.append(contract)
        except Exception as exc:
            quarantined.append({"row": idx, "data": cleaned, "error": str(exc)})

    loaded_count = 0
    if valid_rows:
        with psycopg.connect(engine.conn_str) as conn:
            with conn.cursor() as cur:
                for p in valid_rows:
                    cur.execute(
                        """
                        INSERT INTO products (workspace_id, sku, product_name, category, unit_cost, unit_price, stock_quantity)
                        VALUES (%s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (sku) DO UPDATE SET
                            product_name = EXCLUDED.product_name,
                            category = EXCLUDED.category,
                            unit_cost = EXCLUDED.unit_cost,
                            unit_price = EXCLUDED.unit_price,
                            stock_quantity = EXCLUDED.stock_quantity;
                        """,
                        (workspace_id, p.sku, p.product_name, p.category, p.unit_cost, p.unit_price, p.stock_quantity),
                    )
                    loaded_count += 1
            conn.commit()

    return {
        "filename": file.filename,
        "valid_loaded": loaded_count,
        "quarantined_count": len(quarantined),
        "quarantined_rows": quarantined[:10],
    }
    cache = getattr(engine, "cache", None)
    if cache is not None:
        cache.invalidate_workspace(workspace_id)


@app.post("/api/ingest/document")
def ingest_knowledge_document(
    title: str = Form(..., min_length=2, max_length=200),
    doc_type: str = Form(default="policy"),
    content: str = Form(..., min_length=10),
    workspace_id: int = Form(default=1),
):
    emb = engine.embedder.encode([f"{title}. {content}"], normalize_embeddings=True)[0].tolist()
    vec_str = "[" + ",".join(f"{x:.6f}" for x in emb) + "]"
    metadata = {"source": "self_service_upload", "doc_type": doc_type}

    with psycopg.connect(engine.conn_str) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO knowledge_documents (workspace_id, title, doc_type, content, metadata, embedding)
                VALUES (%s, %s, %s, %s, %s::jsonb, %s::vector)
                RETURNING doc_id;
                """,
                (workspace_id, title, doc_type, content, json.dumps(metadata), vec_str),
            )
            doc_id = cur.fetchone()[0]
        conn.commit()
    cache = getattr(engine, "cache", None)
    if cache is not None:
        cache.invalidate_workspace(workspace_id)

    return {"status": "indexed", "doc_id": doc_id, "title": title, "embedding_dim": len(emb)}


@app.get("/api/cache/stats")
def get_cache_stats():
    cache = getattr(engine, "cache", None)
    if cache is None:
        return {"enabled": False, "size": 0, "hits": 0, "misses": 0, "hit_rate": 0.0}
    return {"enabled": True, **cache.stats()}


@app.get("/api/audit-logs")
def get_audit_logs():
    with psycopg.connect(engine.conn_str) as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT log_id, user_question, generated_sql, guardrail_passed, guardrail_reason, execution_time_ms, created_at
                FROM ai_query_audit_logs
                ORDER BY log_id DESC
                LIMIT 10;
            """)
            rows = cur.fetchall()
    return [
        {
            "log_id": r[0],
            "user_question": r[1],
            "generated_sql": r[2],
            "guardrail_passed": r[3],
            "guardrail_reason": r[4],
            "execution_time_ms": float(r[5]) if r[5] is not None else 0.0,
            "created_at": r[6].isoformat(),
        }
        for r in rows
    ]


@app.get("/", response_class=HTMLResponse)
def serve_dashboard():
    return """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>DataPulse AI — Enterprise SQL & Hybrid RAG Copilot</title>
  <style>
    :root { --bg: #0f172a; --card: #1e293b; --border: #334155; --text: #f8fafc; --muted: #94a3b8; --accent: #38bdf8; --ok: #22c55e; --bad: #ef4444; }
    * { box-sizing: border-box; font-family: system-ui, -apple-system, sans-serif; }
    body { margin: 0; background: var(--bg); color: var(--text); padding: 24px; }
    .container { max-width: 1140px; margin: 0 auto; }
    header { display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid var(--border); padding-bottom: 16px; margin-bottom: 24px; }
    h1 { margin: 0; font-size: 1.5rem; color: var(--accent); }
    .badge { background: #0284c7; padding: 4px 10px; border-radius: 999px; font-size: 0.78rem; font-weight: 600; }
    .kpis { display: grid; grid-template-columns: repeat(4, minmax(180px, 1fr)); gap: 16px; margin-bottom: 24px; }
    .kpi { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 16px; }
    .kpi-label { color: var(--muted); font-size: 0.85rem; }
    .kpi-val { font-size: 1.6rem; font-weight: 700; margin-top: 6px; }
    .panel { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 20px; margin-bottom: 24px; }
    .grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); gap: 20px; }
    .search-row { display: flex; gap: 10px; }
    input, textarea, select { width: 100%; padding: 10px 12px; border-radius: 8px; border: 1px solid var(--border); background: #0f172a; color: var(--text); font-size: 0.92rem; margin-bottom: 10px; }
    .search-row input { margin-bottom: 0; }
    button { padding: 11px 18px; border-radius: 8px; border: none; background: var(--accent); color: #0f172a; font-weight: 700; cursor: pointer; white-space: nowrap; }
    button:hover { opacity: 0.92; }
    .chips { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px; }
    .chip { background: #0f172a; border: 1px solid var(--border); color: var(--muted); padding: 6px 12px; border-radius: 999px; font-size: 0.82rem; cursor: pointer; }
    .chip:hover { border-color: var(--accent); color: var(--text); }
    pre { background: #0b1120; border: 1px solid var(--border); padding: 12px; border-radius: 8px; overflow-x: auto; color: #7dd3fc; font-size: 0.85rem; }
    table { width: 100%; border-collapse: collapse; margin-top: 12px; font-size: 0.9rem; }
    th, td { text-align: left; padding: 10px; border-bottom: 1px solid var(--border); }
    th { color: var(--muted); font-weight: 600; }
    .status-ok { color: var(--ok); font-weight: 700; }
    .status-bad { color: var(--bad); font-weight: 700; }
    .ingest-msg { margin-top: 8px; font-size: 0.88rem; color: #7dd3fc; }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>DataPulse AI</h1>
        <div style="color: var(--muted); font-size: 0.9rem;">PostgreSQL + pgvector Hybrid RAG, Self-Service Ingestion &amp; ZeroTrust Text-to-SQL</div>
      </div>
      <span class="badge">PostgreSQL 17 • pgvector • FastAPI • CUDA</span>
    </header>

    <div class="kpis">
      <div class="kpi"><div class="kpi-label">Completed Revenue</div><div class="kpi-val" id="kpi-rev">--</div></div>
      <div class="kpi"><div class="kpi-label">Completed Orders</div><div class="kpi-val" id="kpi-ord">--</div></div>
      <div class="kpi"><div class="kpi-label">Active Enterprise Clients</div><div class="kpi-val" id="kpi-cust">--</div></div>
      <div class="kpi"><div class="kpi-label">Blocked SQL Attacks</div><div class="kpi-val" id="kpi-sec" style="color: var(--ok);">--</div></div>
    </div>

    <div class="panel">
      <div class="search-row">
        <input id="q-input" type="text" placeholder="Ask a business SQL question, policy question, or test SQL injection..." value="Show me total revenue and net profit by product" />
        <button onclick="runQuery()">Run AI Query</button>
      </div>
      <div class="chips">
        <span class="chip" onclick="setQ('Show me total revenue and net profit by product')">Revenue &amp; Net Profit by Product</span>
        <span class="chip" onclick="setQ('Break down total customers and revenue by country')">Revenue by Country</span>
        <span class="chip" onclick="setQ('Compare order count and average discount by segment')">Customer Segment Analysis</span>
        <span class="chip" onclick="setQ('What is our refund policy and HNSW RAM recommendation?')">Policy &amp; HNSW Vector Search</span>
        <span class="chip" onclick="setQ('DROP TABLE orders;')">Security Test: DROP TABLE orders;</span>
      </div>
    </div>

    <div class="panel" id="result-box" style="display:none;">
      <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;">
        <div><strong>Intent:</strong> <span id="res-intent"></span> &nbsp;|&nbsp; <strong>Guardrail:</strong> <span id="res-guard"></span></div>
        <div style="color: var(--muted);">Latency: <strong id="res-time"></strong> ms</div>
      </div>
      <div id="sql-section">
        <div style="color: var(--muted); font-size:0.85rem; margin-bottom:4px;">Generated &amp; AST-Validated PostgreSQL Query:</div>
        <pre id="res-sql"></pre>
      </div>
      <div id="table-container"></div>
      <div id="doc-container" style="margin-top:14px;"></div>
    </div>

    <div class="grid-2">
      <div class="panel">
        <h3 style="margin-top:0;">Self-Service CSV Product Ingestion</h3>
        <div style="color:var(--muted); font-size:0.84rem; margin-bottom:10px;">Columns: <code>sku, product_name, category, unit_cost, unit_price, stock_quantity</code></div>
        <input type="file" id="csv-file" accept=".csv" />
        <button onclick="uploadCSV()">Validate &amp; Load CSV</button>
        <div class="ingest-msg" id="csv-msg"></div>
      </div>

      <div class="panel">
        <h3 style="margin-top:0;">Index Policy / Knowledge Document (pgvector)</h3>
        <input type="text" id="doc-title" placeholder="Document title (e.g., EU AI Act Compliance Guide)" />
        <select id="doc-type">
          <option value="policy">policy</option>
          <option value="technical_manual">technical_manual</option>
          <option value="security_sop">security_sop</option>
          <option value="strategy_report">strategy_report</option>
        </select>
        <textarea id="doc-content" rows="2" placeholder="Paste policy or technical documentation text..."></textarea>
        <button onclick="uploadDoc()">Generate Embedding &amp; Index</button>
        <div class="ingest-msg" id="doc-msg"></div>
      </div>
    </div>

    <div class="panel">
      <h3 style="margin-top:0;">Live Governance &amp; Security Audit Log</h3>
      <table>
        <thead><tr><th>ID</th><th>User Question</th><th>Guardrail Status</th><th>Latency</th></tr></thead>
        <tbody id="audit-body"></tbody>
      </table>
    </div>
  </div>

  <script>
    function setQ(text) { document.getElementById('q-input').value = text; runQuery(); }

    async function loadDashboard() {
      const m = await (await fetch('/api/metrics')).json();
      document.getElementById('kpi-rev').innerText = '$' + m.total_revenue.toLocaleString();
      document.getElementById('kpi-ord').innerText = m.completed_orders;
      document.getElementById('kpi-cust').innerText = m.total_customers;
      document.getElementById('kpi-sec').innerText = m.blocked_sql_attacks;

      const logs = await (await fetch('/api/audit-logs')).json();
      const tbody = document.getElementById('audit-body');
      tbody.innerHTML = logs.map(l => `
        <tr>
          <td>#${l.log_id}</td>
          <td>${l.user_question}</td>
          <td class="${l.guardrail_passed ? 'status-ok' : 'status-bad'}">${l.guardrail_passed ? 'PASS' : 'BLOCKED'}: ${l.guardrail_reason}</td>
          <td>${l.execution_time_ms} ms</td>
        </tr>
      `).join('');
    }

    async function runQuery() {
      const question = document.getElementById('q-input').value.trim();
      if (!question) return;
      const res = await (await fetch('/api/query', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question })
      })).json();

      document.getElementById('result-box').style.display = 'block';
      document.getElementById('res-intent').innerText = res.intent;
      document.getElementById('res-time').innerText = res.execution_time_ms;
      const gEl = document.getElementById('res-guard');
      gEl.innerText = (res.guardrail_passed ? 'PASSED — ' : 'BLOCKED — ') + res.guardrail_reason;
      gEl.className = res.guardrail_passed ? 'status-ok' : 'status-bad';

      const sqlSec = document.getElementById('sql-section');
      if (res.generated_sql) {
        sqlSec.style.display = 'block';
        document.getElementById('res-sql').innerText = res.generated_sql;
      } else {
        sqlSec.style.display = 'none';
      }

      const tblDiv = document.getElementById('table-container');
      if (res.sql_results && res.sql_results.length > 0) {
        const cols = Object.keys(res.sql_results[0]);
        tblDiv.innerHTML = '<table><thead><tr>' + cols.map(c => `<th>${c}</th>`).join('') + '</tr></thead><tbody>' +
          res.sql_results.map(r => '<tr>' + cols.map(c => `<td>${r[c]}</td>`).join('') + '</tr>').join('') +
          '</tbody></table>';
      } else {
        tblDiv.innerHTML = '';
      }

      const docDiv = document.getElementById('doc-container');
      if (res.knowledge_sources && res.knowledge_sources.length > 0) {
        docDiv.innerHTML = '<div style="color:var(--muted); font-size:0.85rem; margin-bottom:6px;">Retrieved Vector Knowledge Sources (pgvector Cosine Similarity):</div>' +
          res.knowledge_sources.map(d => `<div style="background:#0b1120; border:1px solid #334155; padding:12px; border-radius:8px; margin-bottom:8px;">
            <strong>${d.title}</strong> <span style="color:#38bdf8;">(Similarity: ${d.similarity_score})</span>
            <p style="margin:6px 0 0; color:#cbd5e1; font-size:0.9rem;">${d.content}</p>
          </div>`).join('');
      } else {
        docDiv.innerHTML = '';
      }

      loadDashboard();
    }

    async function uploadCSV() {
      const inp = document.getElementById('csv-file');
      if (!inp.files.length) { alert('Select a CSV file first.'); return; }
      const fd = new FormData();
      fd.append('file', inp.files[0]);
      const res = await (await fetch('/api/ingest/products-csv', { method: 'POST', body: fd })).json();
      document.getElementById('csv-msg').innerText =
        `Loaded: ${res.valid_loaded} valid rows | Quarantined: ${res.quarantined_count} bad rows`;
      loadDashboard();
    }

    async function uploadDoc() {
      const title = document.getElementById('doc-title').value.trim();
      const doc_type = document.getElementById('doc-type').value;
      const content = document.getElementById('doc-content').value.trim();
      if (!title || !content) { alert('Enter title and content.'); return; }
      const fd = new FormData();
      fd.append('title', title);
      fd.append('doc_type', doc_type);
      fd.append('content', content);
      const res = await (await fetch('/api/ingest/document', { method: 'POST', body: fd })).json();
      document.getElementById('doc-msg').innerText =
        `Indexed Document #${res.doc_id} (${res.embedding_dim}-D vector stored in pgvector)`;
      document.getElementById('doc-title').value = '';
      document.getElementById('doc-content').value = '';
    }

    loadDashboard();
  </script>
</body>
</html>
"""
