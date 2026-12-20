import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.ai.engine import DataPulseAIEngine, SQLGuardrailError


def test_ast_guardrail_blocks_drop():
    engine = DataPulseAIEngine()
    try:
        engine.validate_sql_ast("DROP TABLE orders;")
        raise AssertionError("Expected SQLGuardrailError for DROP TABLE")
    except SQLGuardrailError:
        pass


def test_ast_guardrail_allows_and_caps_select():
    engine = DataPulseAIEngine()
    safe = engine.validate_sql_ast("SELECT product_name FROM products")
    assert safe.upper().startswith("SELECT")
    assert "LIMIT 50" in safe.upper()


if __name__ == "__main__":
    test_ast_guardrail_blocks_drop()
    test_ast_guardrail_allows_and_caps_select()
    print("Smoke tests passed.")
