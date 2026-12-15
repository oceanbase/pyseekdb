"""Regression test for the embedded Quick Start database setup."""

import pytest


def test_embedded_quickstart_creates_database_before_client(tmp_path):
    """README Quick Start: create ``demo`` with AdminClient, then use Client."""
    pytest.importorskip("pylibseekdb")
    import pyseekdb

    path = str(tmp_path / "seekdb.db")

    admin = pyseekdb.AdminClient(path=path)
    try:
        admin.create_database("demo")
        # The README setup can be rerun safely.
        admin.create_database("demo")
        assert "demo" in [database.name for database in admin.list_databases()]
    finally:
        admin.close()

    client = pyseekdb.Client(path=path, database="demo")
    try:
        collection = client.get_or_create_collection("my_collection")
        assert collection.name == "my_collection"
    finally:
        client.close()
