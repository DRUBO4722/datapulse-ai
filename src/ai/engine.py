import os
import re
import time
from typing import Any

import psycopg
import sqlglot
import torch
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from sqlglot import exp

load_dotenv()


class SQLGuardrailError(Exception):
    """Raised when an AI-generated SQL query violates read-only security rules."""


class DataPulseAIEngine:
    ALLOWED_TABLES = {"workspaces", "products", "customers", "orders", "knowledge_documents"}

    def __init__(self):
        self.conn_str = (
            f"postgresql://{os.getenv('POSTGRES_USER')}:{os.getenv('POSTGRES_PASSWORD')}"
            f"@localhost:{os.getenv('POSTGRES_PORT')}/{os.getenv('POSTGRES_DB')}"
        )
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2", device=device)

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

        # Block any nested write/DDL expressions
        forbidden_nodes = (exp.Drop, exp.Delete, exp.Update, exp.Insert, exp.Alter, exp.Create, exp.Command)
        if stmt.find(*forbidden_nodes):
            raise SQLGuardrailError("Blocked forbidden DDL/DML operation inside query.")

        # Enforce table allowlist
        referenced_tables = {t.name.lower() for t in stmt.find_all(exp.Table) if t.name}
        unauthorized = referenced_tables - self.ALLOWED_TABLES
        if unauthorized:
            raise SQLGuardrailError(f"Unauthorized table access blocked: {unauthorized}")

        # Enforce LIMIT safety cap
        if stmt.args.get("limit") is None:
            cleaned = f"{cleaned} LIMIT 50"

        return cleaned

    # ---------------------------------------------------------
    # 2. Intent Router (SQL Analytics vs Vector Knowledge)
    # ---------------------------------------------------------
    def classify_intent(self, question: str) -> str:
        q = question.lower()
        # Direct SQL injection / malicious test detection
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
    def generate_sql(self, question: str) -> str:
        q = question.lower().strip()

        # Pass through raw SQL if user/attacker explicitly wrote SQL commands (to test AST guardrail)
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

        # Default executive revenue breakdown by product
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

    # ---------------------------------------------------------
    # 4. Hybrid Retrieval (pgvector Cosine Similarity + Lexical)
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
        intent = self.classify_intent(question)
        generated_sql = None
        sql_rows = []
        sql_columns = []
        knowledge_hits = []
        guardrail_passed = True
        guardrail_reason = "Passed AST validation"

        with psycopg.connect(self.conn_str) as conn:
            with conn.cursor() as cur:
                if intent in ("sql_analytics", "hybrid"):
                    raw_sql = self.generate_sql(question)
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
                    except SQLGuardrailError as sec_err:
                        guardrail_passed = False
                        guardrail_reason = str(sec_err)
                        generated_sql = raw_sql

                if guardrail_passed and intent in ("vector_rag", "hybrid"):
                    knowledge_hits = self.retrieve_knowledge(cur, question, top_k=2)
                    if intent == "vector_rag":
                        guardrail_reason = "Vector RAG retrieval (no SQL executed)"

                elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)

                # Log every query into ai_query_audit_logs
                cur.execute(
                    """
                    INSERT INTO ai_query_audit_logs
                        (workspace_id, user_question, generated_sql, guardrail_passed, guardrail_reason, execution_time_ms)
                    VALUES (%s, %s, %s, %s, %s, %s);
                    """,
                    (workspace_id, question, generated_sql, guardrail_passed, guardrail_reason, elapsed_ms),
                )
            conn.commit()

        return {
            "question": question,
            "intent": intent,
            "guardrail_passed": guardrail_passed,
            "guardrail_reason": guardrail_reason,
            "execution_time_ms": elapsed_ms,
            "generated_sql": generated_sql,
            "sql_results": sql_rows,
            "knowledge_sources": knowledge_hits,
        }


if __name__ == "__main__":
    engine = DataPulseAIEngine()

    test_queries = [
        "Show me total revenue and net profit by product",
        "What is our refund policy and HNSW RAM recommendation?",
        "DROP TABLE orders;"
    ]

    for q in test_queries:
        print("=" * 65)
        res = engine.ask(q)
        print(f"Question : {res['question']}")
        print(f"Intent   : {res['intent']} | Guardrail: {res['guardrail_passed']} ({res['guardrail_reason']}) | {res['execution_time_ms']} ms")
        if res["sql_results"]:
            print(f"Top SQL Row: {res['sql_results'][0]}")
        if res["knowledge_sources"]:
            print(f"Top Doc  : {res['knowledge_sources'][0]['title']} (score={res['knowledge_sources'][0]['similarity_score']})")

    print("=" * 65)
