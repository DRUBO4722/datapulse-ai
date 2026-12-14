-- 1. Enable pgvector extension for AI embeddings
CREATE EXTENSION IF NOT EXISTS vector;

-- 2. Workspaces (Multi-tenant support for real-world clients)
CREATE TABLE IF NOT EXISTS workspaces (
    workspace_id SERIAL PRIMARY KEY,
    workspace_name VARCHAR(120) NOT NULL UNIQUE,
    industry VARCHAR(80) NOT NULL,
    plan_tier VARCHAR(30) NOT NULL DEFAULT 'enterprise',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 3. Products Catalog
CREATE TABLE IF NOT EXISTS products (
    product_id SERIAL PRIMARY KEY,
    workspace_id INT NOT NULL REFERENCES workspaces(workspace_id) ON DELETE CASCADE,
    sku VARCHAR(50) NOT NULL UNIQUE,
    product_name VARCHAR(150) NOT NULL,
    category VARCHAR(80) NOT NULL,
    unit_cost NUMERIC(10, 2) NOT NULL CHECK (unit_cost >= 0),
    unit_price NUMERIC(10, 2) NOT NULL CHECK (unit_price >= 0),
    stock_quantity INT NOT NULL DEFAULT 0 CHECK (stock_quantity >= 0),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 4. Customers Table
CREATE TABLE IF NOT EXISTS customers (
    customer_id SERIAL PRIMARY KEY,
    workspace_id INT NOT NULL REFERENCES workspaces(workspace_id) ON DELETE CASCADE,
    full_name VARCHAR(120) NOT NULL,
    email VARCHAR(150) NOT NULL UNIQUE,
    country VARCHAR(80) NOT NULL,
    segment VARCHAR(40) NOT NULL CHECK (segment IN ('Enterprise', 'SMB', 'Consumer')),
    joined_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 5. Orders Fact Table
CREATE TABLE IF NOT EXISTS orders (
    order_id SERIAL PRIMARY KEY,
    workspace_id INT NOT NULL REFERENCES workspaces(workspace_id) ON DELETE CASCADE,
    customer_id INT NOT NULL REFERENCES customers(customer_id) ON DELETE RESTRICT,
    product_id INT NOT NULL REFERENCES products(product_id) ON DELETE RESTRICT,
    quantity INT NOT NULL CHECK (quantity > 0),
    discount_pct NUMERIC(5, 2) NOT NULL DEFAULT 0.00 CHECK (discount_pct >= 0 AND discount_pct <= 100),
    total_amount NUMERIC(12, 2) NOT NULL CHECK (total_amount >= 0),
    order_status VARCHAR(30) NOT NULL CHECK (order_status IN ('completed', 'pending', 'cancelled', 'refunded')),
    ordered_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Performance Indexes for fast analytical SQL queries
CREATE INDEX IF NOT EXISTS idx_orders_workspace_date ON orders (workspace_id, ordered_at DESC);
CREATE INDEX IF NOT EXISTS idx_orders_status ON orders (order_status);
CREATE INDEX IF NOT EXISTS idx_products_category ON products (category);

-- 6. Unstructured Knowledge Base with Vector Embeddings (384 dims)
CREATE TABLE IF NOT EXISTS knowledge_documents (
    doc_id SERIAL PRIMARY KEY,
    workspace_id INT NOT NULL REFERENCES workspaces(workspace_id) ON DELETE CASCADE,
    title VARCHAR(200) NOT NULL,
    doc_type VARCHAR(50) NOT NULL,
    content TEXT NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    embedding vector(384),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- HNSW Index for fast cosine similarity vector search
CREATE INDEX IF NOT EXISTS idx_knowledge_embedding_hnsw
ON knowledge_documents USING hnsw (embedding vector_cosine_ops);

-- 7. AI Query Audit & Observability Logs
CREATE TABLE IF NOT EXISTS ai_query_audit_logs (
    log_id SERIAL PRIMARY KEY,
    workspace_id INT NOT NULL REFERENCES workspaces(workspace_id) ON DELETE CASCADE,
    user_question TEXT NOT NULL,
    generated_sql TEXT,
    guardrail_passed BOOLEAN NOT NULL DEFAULT TRUE,
    guardrail_reason TEXT,
    execution_time_ms NUMERIC(10, 2),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
