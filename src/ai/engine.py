import json
import logging
import os
import re
import time
import urllib.error
import urllib.request
from typing import Any
from src.ai.cache import TTLQueryCache

import psycopg
import sqlglot
import torch
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from sqlglot import exp

logger = logging.getLogger(__name__)

load_dotenv()


class SQLGuardrailError(Exception):
    """Raised when an AI-generated SQL query violates read-only security rules."""


class DataPulseAIEngine:
    ALLOWED_TABLES = {"workspaces", "products", "customers", "orders", "knowledge_documents"}

    SCHEMA_CONTEXT = """
PostgreSQL tables (read-only SELECT only):
- workspaces(workspace_id, workspace_name, industry, plan_tier)
- products(product_id, workspace_id, sku, product_name, category, unit_cost, unit_price, stock_quantity)
- customers(customer_id, workspace_id, full_name, email, country, segment)
- orders(order_id, workspace_id, customer_id, product_id, quantity, discount_pct, total_amount, order_status, ordered_at)
  where order_status in ('completed', 'pending', 'cancelled', 'refunded')
- knowledge_documents(doc_id, workspace_id, title, doc_type, content, metadata)
"""

    def __init__(self):
        self.cache = TTLQueryCache(ttl_seconds=300.0, max_size=256)
        self.conn_str = (
            f"postgresql://{os.getenv('POSTGRES_USER')}:{os.getenv('POSTGRES_PASSWORD')}"
            f"@localhost:{os.getenv('POSTGRES_PORT')}/{os.getenv('POSTGRES_DB')}"
        )
        self.ollama_url = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
        self.ollama_model = os.getenv("OLLAMA_MODEL", "qwen2.5-coder:7b")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2", device=device)

    # ---------------------------------------------------------
    # 0. Ollama Local LLM Helper (with safe timeout & fallback)
    # ---------------------------------------------------------
    def _call_ollama(self, prompt: str, timeout: int = 25) -> str | None:
        keep_alive = os.getenv("OLLAMA_KEEP_ALIVE", "30m")
        payload = json.dumps({
            "model": self.ollama_model,
            "prompt": prompt,
            "stream": False,
            "keep_alive": keep_alive,
            "options": {"temperature": 0.1},
        }).encode("utf-8")

        req = urllib.request.Request(
            f"{self.ollama_url}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return (data.get("response") or "").strip()
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            logger.warning(
                "Ollama request failed model=%s url=%s timeout=%s error=%s",
                self.ollama_model,
                self.ollama_url,
                timeout,
                exc,
            )
            return None

    # ---------------------------------------------------------
    # 1. ZeroTrust AST SQL Security Guardrail
    # ---------------------------------------------------------
    def validate_sql_ast(self, sql: str) -> str:
        cleaned = sql.strip().rstrip(";")
        if not cleaned:
            raise SQLGuardrailError("Empty SQL query is not allowed.")

        try:
            parsed_statements = sqlglot.parse(cleaned, read="postgres")
        except Exception as exc:
            raise SQLGuardrailError(f"SQL syntax parse failed: {exc}") from exc

        if len(parsed_statements) != 1:
            raise SQLGuardrailError("Multiple stacked SQL statements are blocked.")

        stmt = parsed_statements[0]
        if not isinstance(stmt, exp.Select):
            raise SQLGuardrailError(f"Blocked non-SELECT statement type: {type(stmt).__name__}")

        forbidden_nodes = (exp.Drop, exp.Delete, exp.Update, exp.Insert, exp.Alter, exp.Create, exp.Command)
        if stmt.find(*forbidden_nodes):
            raise SQLGuardrailError("Blocked forbidden DDL/DML operation inside query.")

        referenced_tables = {t.name.lower() for t in stmt.find_all(exp.Table) if t.name}
        unauthorized = referenced_tables - self.ALLOWED_TABLES
        if unauthorized:
            raise SQLGuardrailError(f"Unauthorized table access blocked: {unauthorized}")

        if stmt.args.get("limit") is None:
            cleaned = f"{cleaned} LIMIT 50"

        return cleaned

    # ---------------------------------------------------------
    # 2. Intent Router (SQL Analytics vs Vector Knowledge)
    # ---------------------------------------------------------
    def classify_intent(self, question: str) -> str:
        q = question.lower()
        if any(kw in q for kw in ["drop table", "delete from", "truncate ", "update orders", "alter table"]):
            return "sql_analytics"

        sql_keywords = [
            "revenue", "sales", "total", "count", "how many", "top", "product",
            "customer", "country", "segment", "profit", "margin", "order", "discount", "stock"
        ]
        doc_keywords = [
            "policy", "refund", "sla", "architecture", "hnsw", "memory", "ram",
            "guardrail", "security", "strategy", "expansion", "europe", "bundle", "guide"
        ]

        sql_score = sum(1 for k in sql_keywords if k in q)
        doc_score = sum(1 for k in doc_keywords if k in q)

        if sql_score > 0 and doc_score > 0:
            return "hybrid"
        if doc_score > sql_score:
            return "vector_rag"
        return "sql_analytics"

    # ---------------------------------------------------------
    # 3. Natural Language to Analytical PostgreSQL Generator
    # ---------------------------------------------------------
    def _fallback_sql(self, question: str) -> str:
        q = question.lower().strip()
        if re.match(r"^(select|drop|delete|update|insert|alter|truncate)\b", q):
            return question.strip()

        if "profit" in q or "margin" in q:
            return """
                SELECT p.product_name, p.category,
                       SUM(o.quantity) AS units_sold,
                       ROUND(SUM(o.total_amount), 2) AS net_revenue,
                       ROUND(SUM(o.total_amount - (p.unit_cost * o.quantity)), 2) AS net_profit
                FROM orders o
                JOIN products p ON o.product_id = p.product_id
                WHERE o.order_status = 'completed'
                GROUP BY p.product_name, p.category
                ORDER BY net_profit DESC
            """.strip()

        if "country" in q or "region" in q:
            return """
                SELECT c.country,
                       COUNT(DISTINCT c.customer_id) AS total_customers,
                       COUNT(o.order_id) AS completed_orders,
                       ROUND(COALESCE(SUM(o.total_amount), 0), 2) AS total_revenue
                FROM customers c
                LEFT JOIN orders o ON c.customer_id = o.customer_id AND o.order_status = 'completed'
                GROUP BY c.country
                ORDER BY total_revenue DESC
            """.strip()

        if "segment" in q:
            return """
                SELECT c.segment,
                       COUNT(o.order_id) AS order_count,
                       ROUND(SUM(o.total_amount), 2) AS total_revenue,
                       ROUND(AVG(o.discount_pct), 2) AS avg_discount_pct
                FROM orders o
                JOIN customers c ON o.customer_id = c.customer_id
                WHERE o.order_status = 'completed'
                GROUP BY c.segment
                ORDER BY total_revenue DESC
            """.strip()

        if "status" in q or "refund" in q or "cancel" in q:
            return """
                SELECT order_status,
                       COUNT(*) AS order_count,
                       ROUND(SUM(total_amount), 2) AS total_value
                FROM orders
                GROUP BY order_status
                ORDER BY order_count DESC
            """.strip()

        return """
            SELECT p.sku, p.product_name, p.category,
                   SUM(o.quantity) AS total_units,
                   ROUND(SUM(o.total_amount), 2) AS total_revenue
            FROM orders o
            JOIN products p ON o.product_id = p.product_id
            WHERE o.order_status = 'completed'
            GROUP BY p.sku, p.product_name, p.category
            ORDER BY total_revenue DESC
        """.strip()

    def generate_sql(self, question: str, error_feedback: str | None = None) -> tuple[str, str]:
        q = question.strip()
        if re.match(r"^(select|drop|delete|update|insert|alter|truncate)\b", q.lower()):
            return q, "direct_sql_input"

        feedback_block = ""
        if error_feedback:
            feedback_block = f"\nPrevious attempt failed with error: {error_feedback}\nFix the SQL query so it is valid PostgreSQL SELECT.\n"
        prompt = (
            "You are a PostgreSQL data analyst. Output ONLY a single valid read-only SELECT query "
            "(no markdown fences, no explanation).\n"
            f"{self.SCHEMA_CONTEXT}{feedback_block}\n"
            f"Question: {q}\nSQL:"
        )
        llm_out = self._call_ollama(prompt)
        if llm_out:
            sql_match = re.search(r"```(?:sql)?\s*(.*?)```", llm_out, flags=re.S | re.I)
            candidate = (sql_match.group(1) if sql_match else llm_out).strip().rstrip(";")
            try:
                self.validate_sql_ast(candidate)
                return candidate, f"ollama:{self.ollama_model}"
            except SQLGuardrailError:
                pass

        return self._fallback_sql(q), "deterministic_fallback"

    def synthesize_answer(self, question: str, sql_rows: list[dict], docs: list[dict]) -> str | None:
        if not sql_rows and not docs:
            return None
        context = {
            "sql_preview": sql_rows[:5],
            "doc_titles": [d["title"] for d in docs[:2]],
        }
        prompt = (
            "Provide a concise 2-sentence executive summary answering the user's question "
            "using only the provided results.\n"
            f"Question: {question}\n"
            f"Results: {json.dumps(context, default=str)}\nSummary:"
        )
        return self._call_ollama(prompt, timeout=20)

    # ---------------------------------------------------------
    # 4. Hybrid Retrieval (pgvector Cosine Similarity)
    # ---------------------------------------------------------
    def retrieve_knowledge(self, cur, question: str, top_k: int = 2) -> list[dict[str, Any]]:
        q_emb = self.embedder.encode([question], normalize_embeddings=True)[0].tolist()
        vec_str = "[" + ",".join(f"{x:.6f}" for x in q_emb) + "]"

        cur.execute(
            """
            SELECT doc_id, title, doc_type, content, metadata,
                   ROUND((1 - (embedding <=> %s::vector))::numeric, 4) AS similarity_score
            FROM knowledge_documents
            ORDER BY embedding <=> %s::vector ASC
            LIMIT %s;
            """,
            (vec_str, vec_str, top_k),
        )
        rows = cur.fetchall()
        return [
            {
                "doc_id": r[0],
                "title": r[1],
                "doc_type": r[2],
                "content": r[3],
                "metadata": r[4],
                "similarity_score": float(r[5]),
            }
            for r in rows
        ]

    # ---------------------------------------------------------
    # 5. Main Unified Query Execution + Audit Logging
    # ---------------------------------------------------------
    def ask(self, question: str, workspace_id: int = 1) -> dict[str, Any]:
        start_time = time.perf_counter()
        cache = getattr(self, "cache", None)
        if cache is not None:
            cached = cache.get(workspace_id, question)
            if cached is not None:
                cached["cache_hit"] = True
                cached["execution_time_ms"] = round((time.perf_counter() - start_time) * 1000, 2)
                return cached
        intent = self.classify_intent(question)
        generated_sql = None
        sql_source = "none"
        sql_rows = []
        sql_columns = []
        knowledge_hits = []
        guardrail_passed = True
        guardrail_reason = "Passed AST validation"

        with psycopg.connect(self.conn_str) as conn:
            with conn.cursor() as cur:
                sql_attempts = 0
                max_retries = 2
                if intent in ("sql_analytics", "hybrid"):
                    last_error: str | None = None
                    for attempt in range(max_retries + 1):
                        sql_attempts = attempt + 1
                        raw_sql, sql_source = self.generate_sql(question, error_feedback=last_error)
                        try:
                            safe_sql = self.validate_sql_ast(raw_sql)
                            generated_sql = safe_sql
                            cur.execute(safe_sql)
                            sql_columns = [desc.name for desc in cur.description]
                            fetched = cur.fetchall()
                            sql_rows = [
                                {col: (float(val) if hasattr(val, "is_finite") else val) for col, val in zip(sql_columns, row)}
                                for row in fetched
                            ]
                            break
                        except SQLGuardrailError as sec_err:
                            guardrail_passed = False
                            guardrail_reason = str(sec_err)
                            generated_sql = raw_sql
                            break
                        except psycopg.Error as db_err:
                            conn.rollback()
                            last_error = str(db_err).strip()
                            generated_sql = raw_sql
                            if attempt == max_retries:
                                guardrail_passed = False
                                guardrail_reason = f"SQL execution failed after {sql_attempts} attempts: {last_error}" 

                if guardrail_passed and intent in ("vector_rag", "hybrid"):
                    knowledge_hits = self.retrieve_knowledge(cur, question, top_k=2)
                    if intent == "vector_rag":
                        guardrail_reason = "Vector RAG retrieval (no SQL executed)"

                summary = self.synthesize_answer(question, sql_rows, knowledge_hits) if guardrail_passed else None
                elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)

                cur.execute(
                    """
                    INSERT INTO ai_query_audit_logs
                        (workspace_id, user_question, generated_sql, guardrail_passed, guardrail_reason, execution_time_ms)
                    VALUES (%s, %s, %s, %s, %s, %s);
                    """,
                    (workspace_id, question, generated_sql, guardrail_passed, guardrail_reason, elapsed_ms),
                )
            conn.commit()

        response_payload = {
            "question": question,
            "intent": intent,
            "sql_source": sql_source,
            "sql_attempts": sql_attempts,
            "summary": summary,
            "guardrail_passed": guardrail_passed,
            "guardrail_reason": guardrail_reason,
            "execution_time_ms": elapsed_ms,
            "generated_sql": generated_sql,
            "sql_results": sql_rows,
            "knowledge_sources": knowledge_hits,
            "cache_hit": False,
        }
        cache = getattr(self, "cache", None)
        if cache is not None and guardrail_passed:
            cache.set(workspace_id, question, response_payload)
        return response_payload


if __name__ == "__main__":
    engine = DataPulseAIEngine()
    res = engine.ask("Show me total revenue and net profit by product")
    print("Source :", res["sql_source"], "| Latency:", res["execution_time_ms"], "ms")
    print("Summary:", res["summary"])
    print("Top Row:", res["sql_results"][0] if res["sql_results"] else None)
