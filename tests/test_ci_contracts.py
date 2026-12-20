import sys
from decimal import Decimal
from pathlib import Path

import pytest
import sqlglot
from pydantic import ValidationError
from sqlglot import exp

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def validate_read_only_sql(sql: str) -> str:
    allowed_tables = {"workspaces", "products", "customers", "orders", "knowledge_documents"}
    cleaned = sql.strip().rstrip(";")
    stmts = sqlglot.parse(cleaned, read="postgres")
    assert len(stmts) == 1
    stmt = stmts[0]
    assert isinstance(stmt, exp.Select)
    forbidden = (exp.Drop, exp.Delete, exp.Update, exp.Insert, exp.Alter, exp.Create, exp.Command)
    assert stmt.find(*forbidden) is None
    tables = {t.name.lower() for t in stmt.find_all(exp.Table) if t.name}
    assert not (tables - allowed_tables)
    return cleaned


def test_blocks_drop_and_allows_select():
    with pytest.raises(AssertionError):
        validate_read_only_sql("DROP TABLE orders;")
    out = validate_read_only_sql("SELECT sku, unit_price FROM products")
    assert out.upper().startswith("SELECT")


def test_product_contract_validation():
    from pydantic import BaseModel, Field, model_validator

    class ProductContract(BaseModel):
        sku: str = Field(min_length=4, max_length=50)
        unit_cost: Decimal = Field(gt=0)
        unit_price: Decimal = Field(gt=0)
        stock_quantity: int = Field(ge=0)

        @model_validator(mode="after")
        def check_margin(self):
            if self.unit_price < self.unit_cost:
                raise ValueError("price < cost")
            return self

    ok = ProductContract(sku="DP-101", unit_cost=Decimal("50"), unit_price=Decimal("99"), stock_quantity=10)
    assert ok.sku == "DP-101"

    with pytest.raises(ValidationError):
        ProductContract(sku="BAD", unit_cost=Decimal("200"), unit_price=Decimal("50"), stock_quantity=-1)
