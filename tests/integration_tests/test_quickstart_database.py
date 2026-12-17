"""Regression tests for the embedded Quick Start database setup."""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

# Keep database files off system temp directories, which may be tmpfs and reject O_DIRECT.
REPO_ROOT = Path(__file__).resolve().parents[2]
SEEKDB_TEST_DATA_ROOT = Path(os.environ.get("SEEKDB_TEST_DATA_ROOT", str(REPO_ROOT / ".seekdb-test-data")))
_CHECK_PASSED = "Embedded Quick Start check passed"


@pytest.fixture
def embedded_store_path():
    """Return a fresh store path under SEEKDB_TEST_DATA_ROOT and clean it up afterwards."""
    SEEKDB_TEST_DATA_ROOT.mkdir(parents=True, exist_ok=True)
    store_dir = Path(tempfile.mkdtemp(prefix="quickstart-", dir=SEEKDB_TEST_DATA_ROOT))
    try:
        yield str(store_dir / "seekdb.db")
    finally:
        shutil.rmtree(store_dir, ignore_errors=True)


def _run_in_fresh_process(check: str, store_path: str) -> None:
    pytest.importorskip("pylibseekdb")
    # Legacy pylibseekdb keeps a process-wide instance alive after clients close.
    result = subprocess.run(  # noqa: S603 - run this test file with the current interpreter
        [sys.executable, str(Path(__file__).resolve()), check, store_path],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout
    # pylibseekdb can mask a failed child's exit status.
    assert _CHECK_PASSED in result.stdout.splitlines(), result.stdout


def _check_creates_database_before_client(embedded_store_path: str) -> None:
    """README Quick Start: ``demo`` is created with AdminClient, then used by Client."""
    import pyseekdb

    admin = pyseekdb.AdminClient(path=embedded_store_path)
    try:
        initial_databases = {database.name for database in admin.list_databases()}
        assert "test" in initial_databases
        assert "demo" not in initial_databases

        admin.create_database("demo")
        # The README setup can be rerun safely.
        admin.create_database("demo")
        assert "demo" in {database.name for database in admin.list_databases()}
    finally:
        admin.close()

    client = pyseekdb.Client(path=embedded_store_path, database="demo")
    try:
        collection = client.get_or_create_collection("my_collection")
        assert collection.name == "my_collection"
        assert {item.name for item in client.list_collections()} == {"my_collection"}
    finally:
        client.close()

    # The collection must belong to `demo`, not to the built-in `test` database.
    test_client = pyseekdb.Client(path=embedded_store_path, database="test")
    try:
        assert not test_client.has_collection("my_collection")
    finally:
        test_client.close()


def _check_missing_database(embedded_store_path: str) -> None:
    """Client only connects to existing databases; it must not create ``demo``."""
    import pyseekdb

    client = pyseekdb.Client(path=embedded_store_path, database="demo")
    try:
        with pytest.raises(ValueError, match=r"Unknown database 'demo'|1049"):
            client.get_or_create_collection("probe")
    finally:
        client.close()

    # Creating the database explicitly makes the same operation succeed.
    admin = pyseekdb.AdminClient(path=embedded_store_path)
    try:
        admin.create_database("demo")
    finally:
        admin.close()

    client = pyseekdb.Client(path=embedded_store_path, database="demo")
    try:
        collection = client.get_or_create_collection("probe")
        assert collection.name == "probe"
    finally:
        client.close()


def test_embedded_quickstart_creates_database_before_client(embedded_store_path: str) -> None:
    _run_in_fresh_process("create_database", embedded_store_path)


def test_embedded_client_does_not_create_missing_database(embedded_store_path: str) -> None:
    _run_in_fresh_process("missing_database", embedded_store_path)


if __name__ == "__main__":
    sys.path.insert(0, str(REPO_ROOT / "src"))
    checks = {
        "create_database": _check_creates_database_before_client,
        "missing_database": _check_missing_database,
    }
    check_name, store_path = sys.argv[1:]
    checks[check_name](store_path)
    print(_CHECK_PASSED, flush=True)
