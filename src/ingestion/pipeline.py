import json
import os
import random
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Literal

import psycopg
import torch
from dotenv import load_dotenv
from faker import Faker
from pydantic import BaseModel, Field, ValidationError, model_validator
from sentence_transformers import SentenceTransformer

load_dotenv()
fake = Faker()
Faker.seed(42)
random.seed(42)

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")


# ---------------------------------------------------------
# 1. Data Quality Contracts (Pydantic Schemas)
# ---------------------------------------------------------
class ProductContract(BaseModel):
    sku: str = Field(min_length=4, max_length=50)
    product_name: str = Field(min_length=2, max_length=150)
    category: str = Field(min_length=2, max_length=80)
    unit_cost: Decimal = Field(gt=0)
    unit_price: Decimal = Field(gt=0)
    stock_quantity: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_margin(self):
        if self.unit_price < self.unit_cost:
            raise ValueError(f"unit_price ({self.unit_price}) cannot be lower than unit_cost ({self.unit_cost})")
        return self


class CustomerContract(BaseModel):
    full_name: str = Field(min_length=2, max_length=120)
    email: str = Field(pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
    country: str = Field(min_length=2, max_length=80)
    segment: Literal["Enterprise", "SMB", "Consumer"]


class OrderContract(BaseModel):
    customer_email: str
    product_sku: str
    quantity: int = Field(gt=0, le=1000)
    discount_pct: Decimal = Field(ge=0, le=60)
    order_status: Literal["completed", "pending", "cancelled", "refunded"]
    ordered_at: datetime


# ---------------------------------------------------------
# 2. Generate Realistic Raw Business & Knowledge Data
# ---------------------------------------------------------
def generate_raw_data():
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    products = [
        {"sku": "DP-CLD-101", "product_name": "DataPulse Cloud Warehouse Pro", "category": "Cloud Infrastructure", "unit_cost": "120.00", "unit_price": "299.00", "stock_quantity": 500},
        {"sku": "DP-AI-201", "product_name": "NeuralQuery Enterprise Copilot", "category": "AI Software", "unit_cost": "85.00", "unit_price": "249.00", "stock_quantity": 400},
        {"sku": "DP-ETL-301", "product_name": "StreamForge Real-Time Connector", "category": "Data Engineering", "unit_cost": "45.00", "unit_price": "129.00", "stock_quantity": 650},
        {"sku": "DP-SEC-401", "product_name": "ZeroTrust SQL Guardrail Suite", "category": "Security & Governance", "unit_cost": "60.00", "unit_price": "179.00", "stock_quantity": 300},
        {"sku": "DP-VEC-501", "product_name": "VectorScale HNSW Index Engine", "category": "AI Software", "unit_cost": "95.00", "unit_price": "279.00", "stock_quantity": 250},
        {"sku": "DP-ANL-601", "product_name": "Executive BI Predictive Pack", "category": "Analytics", "unit_cost": "35.00", "unit_price": "99.00", "stock_quantity": 800},
        # Intentional corrupted record to test Data Quality Gatekeeper
        {"sku": "BAD-999", "product_name": "Corrupted Loss Item", "category": "Analytics", "unit_cost": "500.00", "unit_price": "50.00", "stock_quantity": -5},
    ]

    countries = ["Italy", "Germany", "United States", "United Kingdom", "France", "Netherlands", "Canada"]
    segments = ["Enterprise", "SMB", "Consumer"]
    customers = []
    for i in range(1, 51):
        customers.append({
            "full_name": fake.name(),
            "email": f"client{i}.{fake.user_name()}@enterprise-corp.io",
            "country": random.choice(countries),
            "segment": random.choices(segments, weights=[0.35, 0.40, 0.25])[0],
        })
    # Intentional invalid customer
    customers.append({"full_name": "Invalid User", "email": "not-an-email", "country": "Italy", "segment": "UnknownTier"})

    valid_skus = [p["sku"] for p in products if not p["sku"].startswith("BAD")]
    valid_emails = [c["email"] for c in customers if "@" in c["email"]]
    statuses = ["completed", "pending", "cancelled", "refunded"]
    now = datetime.now(timezone.utc)

    orders = []
    for _ in range(300):
        orders.append({
            "customer_email": random.choice(valid_emails),
            "product_sku": random.choice(valid_skus),
            "quantity": random.randint(1, 15),
            "discount_pct": str(random.choice([0, 5, 10, 15, 20])),
            "order_status": random.choices(statuses, weights=[0.72, 0.14, 0.08, 0.06])[0],
            "ordered_at": (now - timedelta(days=random.randint(0, 180))).isoformat(),
        })
    # Intentional corrupted order
    orders.append({
        "customer_email": valid_emails[0],
        "product_sku": valid_skus[0],
        "quantity": -3,
        "discount_pct": "95",
        "order_status": "completed",
        "ordered_at": now.isoformat(),
    })

    docs = [
        {
            "title": "Enterprise Refund & Cancellation Policy 2026",
            "doc_type": "policy",
            "content": "Enterprise and SMB customers can request a full refund within 30 days of purchase if SLA uptime falls below 99.9%. Cancelled orders prior to provisioning incur zero fees. Discounts above 15% require VP approval.",
            "metadata": {"department": "Finance & Legal", "version": "2026.1"}
        },
        {
            "title": "DataPulse Cloud Warehouse & VectorScale Architecture Guide",
            "doc_type": "technical_manual",
            "content": "DataPulse Cloud Warehouse Pro integrates PostgreSQL relational storage with HNSW vector indexing via VectorScale. Recommended memory allocation is 4GB RAM per 1 million 384-dimensional vectors for sub-15ms recall@10.",
            "metadata": {"department": "Engineering", "version": "3.4"}
        },
        {
            "title": "ZeroTrust SQL Guardrail Security Standard",
            "doc_type": "security_sop",
            "content": "All AI-generated SQL queries must be strictly read-only SELECT statements. DDL and DML commands such as DROP, DELETE, UPDATE, ALTER, and TRUNCATE are blocked at the AST parser level and logged to ai_query_audit_logs.",
            "metadata": {"department": "InfoSec", "version": "2.0"}
        },
        {
            "title": "Q3-Q4 European Market Expansion & Pricing Strategy",
            "doc_type": "strategy_report",
            "content": "Italy, Germany, and the Netherlands represent our fastest-growing Enterprise markets in Europe. Bundling NeuralQuery Enterprise Copilot with StreamForge Real-Time Connector increases average contract value by 34%.",
            "metadata": {"department": "Growth & Sales", "version": "2026.Q4"}
        }
    ]

    (RAW_DIR / "products.json").write_text(json.dumps(products, indent=2))
    (RAW_DIR / "customers.json").write_text(json.dumps(customers, indent=2))
    (RAW_DIR / "orders.json").write_text(json.dumps(orders, indent=2))
    (RAW_DIR / "knowledge_docs.json").write_text(json.dumps(docs, indent=2))


# ---------------------------------------------------------
# 3. Validate, Transform & Load into PostgreSQL + pgvector
# ---------------------------------------------------------
def run_etl_pipeline():
    print("Step 1/4: Generating raw operational & knowledge datasets...")
    generate_raw_data()

    raw_products = json.loads((RAW_DIR / "products.json").read_text())
    raw_customers = json.loads((RAW_DIR / "customers.json").read_text())
    raw_orders = json.loads((RAW_DIR / "orders.json").read_text())
    raw_docs = json.loads((RAW_DIR / "knowledge_docs.json").read_text())

    valid_products, valid_customers, valid_orders = [], [], []
    quarantine_log = []

    print("Step 2/4: Running Pydantic Data Quality Gatekeeper...")
    for item in raw_products:
        try:
            valid_products.append(ProductContract(**item))
        except ValidationError as e:
            quarantine_log.append({"entity": "product", "record": item, "error": str(e.errors()[0]["msg"])})

    for item in raw_customers:
        try:
            valid_customers.append(CustomerContract(**item))
        except ValidationError as e:
            quarantine_log.append({"entity": "customer", "record": item, "error": str(e.errors()[0]["msg"])})

    for item in raw_orders:
        try:
            valid_orders.append(OrderContract(**item))
        except ValidationError as e:
            quarantine_log.append({"entity": "order", "record": item, "error": str(e.errors()[0]["msg"])})

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    (PROCESSED_DIR / "quarantine_report.json").write_text(json.dumps(quarantine_log, indent=2))
    print(f"   -> Validated: {len(valid_products)} products, {len(valid_customers)} customers, {len(valid_orders)} orders")
    print(f"   -> Quarantined (Blocked bad records): {len(quarantine_log)}")

    print("Step 3/4: Generating 384-dim Vector Embeddings for Knowledge Base...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"   -> Embedding inference device: {device.upper()}")
    embedder = SentenceTransformer("all-MiniLM-L6-v2", device=device)
    doc_texts = [f"{d['title']}. {d['content']}" for d in raw_docs]
    embeddings = embedder.encode(doc_texts, normalize_embeddings=True).tolist()

    print("Step 4/4: Loading clean records into PostgreSQL Warehouse...")
    conn_str = (
        f"postgresql://{os.getenv('POSTGRES_USER')}:{os.getenv('POSTGRES_PASSWORD')}"
        f"@localhost:{os.getenv('POSTGRES_PORT')}/{os.getenv('POSTGRES_DB')}"
    )

    with psycopg.connect(conn_str) as conn:
        with conn.cursor() as cur:
            # Upsert default enterprise workspace
            cur.execute(
                """
                INSERT INTO workspaces (workspace_name, industry, plan_tier)
                VALUES ('Venice Tech Holdings', 'Enterprise AI & SaaS', 'enterprise')
                ON CONFLICT (workspace_name) DO UPDATE SET industry = EXCLUDED.industry
                RETURNING workspace_id;
                """
            )
            workspace_id = cur.fetchone()[0]

            # Upsert products
            sku_to_info = {}
            for p in valid_products:
                cur.execute(
                    """
                    INSERT INTO products (workspace_id, sku, product_name, category, unit_cost, unit_price, stock_quantity)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (sku) DO UPDATE SET
                        unit_cost = EXCLUDED.unit_cost,
                        unit_price = EXCLUDED.unit_price,
                        stock_quantity = EXCLUDED.stock_quantity
                    RETURNING product_id, unit_price;
                    """,
                    (workspace_id, p.sku, p.product_name, p.category, p.unit_cost, p.unit_price, p.stock_quantity),
                )
                pid, price = cur.fetchone()
                sku_to_info[p.sku] = (pid, price)

            # Upsert customers
            email_to_id = {}
            for c in valid_customers:
                cur.execute(
                    """
                    INSERT INTO customers (workspace_id, full_name, email, country, segment)
                    VALUES (%s, %s, %s, %s, %s)
                    ON CONFLICT (email) DO UPDATE SET
                        country = EXCLUDED.country,
                        segment = EXCLUDED.segment
                    RETURNING customer_id;
                    """,
                    (workspace_id, c.full_name, c.email, c.country, c.segment),
                )
                email_to_id[c.email] = cur.fetchone()[0]

            # Refresh orders cleanly for reproducible warehouse state
            cur.execute("DELETE FROM orders WHERE workspace_id = %s;", (workspace_id,))
            for o in valid_orders:
                if o.customer_email in email_to_id and o.product_sku in sku_to_info:
                    cid = email_to_id[o.customer_email]
                    pid, unit_price = sku_to_info[o.product_sku]
                    gross = unit_price * Decimal(o.quantity)
                    total_amount = round(gross * (Decimal("100") - o.discount_pct) / Decimal("100"), 2)
                    cur.execute(
                        """
                        INSERT INTO orders (workspace_id, customer_id, product_id, quantity, discount_pct, total_amount, order_status, ordered_at)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s);
                        """,
                        (workspace_id, cid, pid, o.quantity, o.discount_pct, total_amount, o.order_status, o.ordered_at),
                    )

            # Refresh knowledge documents with vector embeddings
            cur.execute("DELETE FROM knowledge_documents WHERE workspace_id = %s;", (workspace_id,))
            for doc, emb in zip(raw_docs, embeddings):
                vec_str = "[" + ",".join(f"{x:.6f}" for x in emb) + "]"
                cur.execute(
                    """
                    INSERT INTO knowledge_documents (workspace_id, title, doc_type, content, metadata, embedding)
                    VALUES (%s, %s, %s, %s, %s::jsonb, %s::vector);
                    """,
                    (workspace_id, doc["title"], doc["doc_type"], doc["content"], json.dumps(doc["metadata"]), vec_str),
                )
        conn.commit()
    print("ETL Pipeline completed successfully!")


if __name__ == "__main__":
    run_etl_pipeline()
