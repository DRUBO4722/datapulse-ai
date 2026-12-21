import pytest

from src.ai.engine import DataPulseAIEngine, SQLGuardrailError


@pytest.fixture(scope="module")
def engine():
    return DataPulseAIEngine.__new__(DataPulseAIEngine)


@pytest.mark.parametrize(
    "malicious_sql",
    [
        "DROP TABLE orders;",
        "DELETE FROM orders WHERE id = 1;",
        "UPDATE orders SET order_status = 'completed';",
        "INSERT INTO orders (id) VALUES (999);",
        "TRUNCATE TABLE orders;",
        "ALTER TABLE orders ADD COLUMN hacked text;",
        "SELECT * FROM orders; DROP TABLE orders;",
        "SELECT * FROM orders /* comment */ ; DELETE FROM orders;",
    ],
)
def test_ast_guardrail_blocks_write_and_stacked_queries(engine, malicious_sql):
    with pytest.raises(SQLGuardrailError):
        engine.validate_sql_ast(malicious_sql)


def test_ast_guardrail_preserves_valid_select_with_limit(engine):
    safe_sql = engine.validate_sql_ast("SELECT order_status, COUNT(*) FROM orders GROUP BY order_status")
    assert "SELECT" in safe_sql.upper()
    assert "LIMIT" in safe_sql.upper()
