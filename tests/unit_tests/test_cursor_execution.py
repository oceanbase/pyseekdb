"""Cursor execution regressions for SQL with literal percent signs."""

from unittest.mock import Mock, patch

import pytest
from pymysql.connections import Connection
from pymysql.cursors import Cursor

from pyseekdb.client.client_base import BaseClient


@pytest.mark.parametrize("use_context_manager", [True, False])
@pytest.mark.parametrize(
    ("sql", "params", "expected"),
    [
        ("SET @text = 'efficiency improved 5% on average'", [], "SET @text = 'efficiency improved 5% on average'"),
        ("SET @record_id = %s", ["record%123"], "SET @record_id = 'record%123'"),
    ],
)
def test_execute_preserves_literal_percent_signs(monkeypatch, use_context_manager, sql, params, expected):
    # Keep PyMySQL's real execute/mogrify behavior without a server connection.
    connection = Connection(defer_connect=True)
    connection.server_status = 0
    query = Mock(return_value=0)
    monkeypatch.setattr(Cursor, "_query", query)
    with patch.multiple(BaseClient, __abstractmethods__=set()):
        client = BaseClient.__new__(BaseClient)

    assert client._execute_query_with_cursor(connection, sql, params, use_context_manager) == []
    query.assert_called_once_with(expected)
