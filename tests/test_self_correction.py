from unittest.mock import MagicMock, patch
import psycopg
from src.ai.engine import DataPulseAIEngine


def _make_mock_conn(execute_side_effects):
    mock_cur = MagicMock()
    def _execute(*args, **kwargs):
        if execute_side_effects:
            item = execute_side_effects.pop(0)
            if isinstance(item, BaseException):
                raise item
            return item
        return None
    mock_cur.execute.side_effect = _execute
    mock_cur.description = [MagicMock()]
    mock_cur.description[0].name = "total_revenue"
    mock_cur.fetchall.return_value = [(1234.56,)]

    mock_conn = MagicMock()
    mock_conn.__enter__.return_value = mock_conn
    mock_conn.cursor.return_value.__enter__.return_value = mock_cur
    return mock_conn


def test_guardrail_error_fails_fast_without_retry():
    engine = DataPulseAIEngine.__new__(DataPulseAIEngine)
    engine.conn_str = "postgresql://unused"

    mock_conn = _make_mock_conn([])
    with patch("src.ai.engine.psycopg.connect", return_value=mock_conn), \
         patch.object(engine, "generate_sql", return_value=("DROP TABLE orders;", "ollama:test")) as mock_gen, \
         patch.object(engine, "synthesize_answer", return_value=None):
        res = engine.ask("DROP TABLE orders;")

    assert res["guardrail_passed"] is False
    assert res["sql_attempts"] == 1
    assert mock_gen.call_count == 1


def test_db_error_triggers_self_correction_retry():
    engine = DataPulseAIEngine.__new__(DataPulseAIEngine)
    engine.conn_str = "postgresql://unused"

    mock_conn = _make_mock_conn([
        psycopg.ProgrammingError("column o.wrong_col does not exist"),
        None,  # second attempt succeeds
        None,  # audit log insert
    ])
    side_effects = [
        ("SELECT o.wrong_col FROM orders o", "ollama:test"),
        ("SELECT SUM(total_amount) AS total_revenue FROM orders", "ollama:test"),
    ]

    with patch("src.ai.engine.psycopg.connect", return_value=mock_conn), \
         patch.object(engine, "generate_sql", side_effect=side_effects) as mock_gen, \
         patch.object(engine, "synthesize_answer", return_value="OK"):
        res = engine.ask("Show me total revenue")

    assert res["guardrail_passed"] is True
    assert res["sql_attempts"] == 2
    assert mock_gen.call_count == 2
    assert "wrong_col" in (mock_gen.call_args_list[1].kwargs.get("error_feedback") or "")
