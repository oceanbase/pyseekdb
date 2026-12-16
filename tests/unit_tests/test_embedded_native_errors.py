"""Unit tests for mapping native embedded binding errors to PyMySQL errors (issue #242)."""

from __future__ import annotations

import importlib
import sys
from types import ModuleType
from typing import Any

import pymysql
import pytest


class SeekdbError(RuntimeError):
    """Stand-in for pylibseekdb.SeekdbError."""


class _CustomCodeError(Exception):
    """Non-binding exception carrying a numeric .code attribute."""

    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


class _FailingNativeCursor:
    def __init__(self, error: BaseException, events: list[str]) -> None:
        self._error = error
        self._events = events

    def execute(self, sql: str) -> int:
        self._events.append(f"execute:{sql}")
        raise self._error

    def close(self) -> None:
        self._events.append("cursor.close")


class _FailingNativeConnection:
    def __init__(self, error: BaseException, events: list[str]) -> None:
        self._error = error
        self._events = events

    def cursor(self) -> _FailingNativeCursor:
        return _FailingNativeCursor(self._error, self._events)


@pytest.fixture
def embedded_module(monkeypatch: pytest.MonkeyPatch):
    """Import the embedded module without loading the native pylibseekdb extension."""
    module_name = "pyseekdb.client.client_seekdb_embedded"
    monkeypatch.setitem(sys.modules, "pylibseekdb", ModuleType("pylibseekdb"))
    sys.modules.pop(module_name, None)
    module = importlib.import_module(module_name)
    yield module
    sys.modules.pop(module_name, None)


@pytest.fixture
def native_client(tmp_path, monkeypatch: pytest.MonkeyPatch, embedded_module: Any):
    # A legacy binding without SeekdbInstance.connection_options selects the native cursor path.
    fake_binding = ModuleType("pylibseekdb")
    fake_binding.SeekdbError = SeekdbError  # type: ignore[attr-defined]
    monkeypatch.setattr(embedded_module, "seekdb", fake_binding)
    monkeypatch.setattr(embedded_module, "_PYLIBSEEKDB_AVAILABLE", True)
    client = embedded_module.SeekdbEmbeddedClient(path=str(tmp_path / "db"))
    assert not client._backend.supports_dbapi_cursor
    return client


def _run(client: Any, error: BaseException) -> tuple[BaseException, list[str]]:
    events: list[str] = []
    conn = _FailingNativeConnection(error, events)
    with pytest.raises(Exception) as exc_info:
        client._execute_query_with_cursor(conn, "DESCRIBE `test`.`some_table`", [], use_context_manager=False)
    return exc_info.value, events


def _run_execute(
    client: Any, error: BaseException, sql: str = "INSERT INTO `t` VALUES ('id1')"
) -> tuple[BaseException, list[str]]:
    events: list[str] = []
    client._connection = _FailingNativeConnection(error, events)
    client._initialized = True
    with pytest.raises(Exception) as exc_info:
        client._execute(sql)
    return exc_info.value, events


def test_missing_table_from_released_binding_becomes_programming_error(native_client) -> None:
    original = SeekdbError("Table `test.some_table` does not exist failed: code=1146")

    raised, events = _run(native_client, original)

    assert type(raised) is pymysql.err.ProgrammingError
    assert raised.args == (1146, "Table `test.some_table` does not exist")
    assert raised.__cause__ is original
    assert events == ["execute:DESCRIBE `test`.`some_table`", "cursor.close"]


def test_structured_error_code_is_preferred(native_client) -> None:
    original = SeekdbError(1146, "Table 'test.some_table' doesn't exist")
    original.code = 1146
    original.errno = 1146
    original.msg = "Table 'test.some_table' doesn't exist"

    raised, _ = _run(native_client, original)

    assert type(raised) is pymysql.err.ProgrammingError
    assert raised.args == (1146, "Table 'test.some_table' doesn't exist")
    assert raised.__cause__ is original


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        (1062, pymysql.err.IntegrityError),
        (1064, pymysql.err.ProgrammingError),
        (4012, pymysql.err.OperationalError),
        (600, pymysql.err.InternalError),
    ],
)
def test_error_class_matches_pymysql(native_client, code: int, expected: type) -> None:
    raised, _ = _run(native_client, SeekdbError(f"some server error failed: code={code}"))

    assert type(raised) is expected
    assert raised.args[0] == code


@pytest.mark.parametrize(
    "original",
    [
        RuntimeError("Cursor.execute: no connection"),
        SeekdbError("seekdb_query failed: code=-1"),
        SeekdbError("syntax error near 'code=1146' in the middle"),
        pymysql.err.ProgrammingError(1146, "already a PyMySQL error"),
    ],
)
def test_errors_without_server_code_propagate_unchanged(native_client, original: BaseException) -> None:
    raised, events = _run(native_client, original)

    assert raised is original
    assert events[-1] == "cursor.close"


def test_execute_write_path_duplicate_key_becomes_integrity_error(native_client) -> None:
    original = SeekdbError("Duplicate entry 'id1' for key 'PRIMARY' failed: code=1062")

    raised, events = _run_execute(native_client, original)

    assert type(raised) is pymysql.err.IntegrityError
    assert raised.args == (1062, "Duplicate entry 'id1' for key 'PRIMARY'")
    assert raised.__cause__ is original
    assert events == ["execute:INSERT INTO `t` VALUES ('id1')", "cursor.close"]


def test_execute_write_path_invalid_argument_becomes_operational_error(native_client) -> None:
    original = SeekdbError("Invalid argument failed: code=1210")

    raised, events = _run_execute(native_client, original)

    assert type(raised) is pymysql.err.OperationalError
    assert raised.args == (1210, "Invalid argument")
    assert raised.__cause__ is original
    assert events[-1] == "cursor.close"


def test_execute_preserves_friendly_namespace_kernel_value_error(native_client) -> None:
    from pyseekdb.client.kernel_errors import namespace_kernel_error_scope

    original = SeekdbError("Table 'c$v2$abc_logic_data_table' doesn't exist failed: code=1146")
    events: list[str] = []
    native_client._connection = _FailingNativeConnection(original, events)
    native_client._initialized = True

    with (
        namespace_kernel_error_scope(collection_name="docs", collection_id="abc"),
        pytest.raises(ValueError, match="Collection 'docs' does not exist") as exc_info,
    ):
        native_client._execute("INSERT INTO `t` VALUES ('id1')")

    assert exc_info.value.__cause__ is original
    assert events[-1] == "cursor.close"


@pytest.mark.parametrize(
    "original",
    [
        FileNotFoundError(2, "No such file or directory"),
        OSError(2, "disk error"),
        _CustomCodeError(1146, "non-binding error with numeric code"),
        ValueError(1146, "non-binding error with integer first arg"),
        RuntimeError("not a binding error failed: code=1146"),
    ],
)
def test_non_binding_errors_propagate_unchanged(native_client, original: BaseException) -> None:
    raised_query, events_query = _run(native_client, original)
    assert raised_query is original
    assert events_query[-1] == "cursor.close"

    raised_exec, events_exec = _run_execute(native_client, original)
    assert raised_exec is original
    assert events_exec[-1] == "cursor.close"


def test_dbapi_error_subclass_from_binding_is_translated(
    tmp_path, monkeypatch: pytest.MonkeyPatch, embedded_module: Any
) -> None:
    class BindingError(Exception):
        pass

    class BindingDatabaseError(BindingError):
        def __init__(self, code: int, msg: str) -> None:
            super().__init__(code, msg)
            self.errno = code
            self.msg = msg

    fake_binding = ModuleType("seekdb")
    fake_binding.Error = BindingError  # type: ignore[attr-defined]
    monkeypatch.setattr(embedded_module, "seekdb", fake_binding)
    monkeypatch.setattr(embedded_module, "_PYLIBSEEKDB_AVAILABLE", True)
    client = embedded_module.SeekdbEmbeddedClient(path=str(tmp_path / "db"))

    original = BindingDatabaseError(1062, "Duplicate entry 'k1' for key 'PRIMARY'")
    raised, events = _run_execute(client, original)

    assert type(raised) is pymysql.err.IntegrityError
    assert raised.args == (1062, "Duplicate entry 'k1' for key 'PRIMARY'")
    assert raised.__cause__ is original
    assert events[-1] == "cursor.close"
