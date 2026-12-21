from unittest.mock import MagicMock, patch
from src.ai.cache import TTLQueryCache
from src.ai.engine import DataPulseAIEngine


def test_ask_caches_successful_query_and_hits_on_repeat():
    engine = DataPulseAIEngine.__new__(DataPulseAIEngine)
    engine.cache = TTLQueryCache(ttl_seconds=60.0)
    engine.conn_str = "postgresql://unused"

    mock_cur = MagicMock()
    mock_cur.description = [MagicMock(name="cnt")]
    mock_cur.description[0].name = "cnt"
    mock_cur.fetchall.return_value = [(42,)]

    mock_conn = MagicMock()
    mock_conn.__enter__.return_value = mock_conn
    mock_conn.cursor.return_value.__enter__.return_value = mock_cur

    with patch("src.ai.engine.psycopg.connect", return_value=mock_conn) as mock_connect, \
         patch.object(engine, "classify_intent", return_value="sql_only"), \
         patch.object(engine, "generate_sql", return_value=("SELECT COUNT(*) AS cnt FROM orders", "ollama:test")), \
         patch.object(engine, "validate_sql_ast", return_value="SELECT COUNT(*) AS cnt FROM orders LIMIT 100"), \
         patch.object(engine, "synthesize_answer", return_value="42 orders"):
        first = engine.ask("How many orders?", workspace_id=1)
        second = engine.ask("how many orders?", workspace_id=1)

    assert first["cache_hit"] is False
    assert second["cache_hit"] is True
    assert second["summary"] == "42 orders"
    assert mock_connect.call_count == 1
