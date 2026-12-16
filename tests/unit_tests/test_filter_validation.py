"""Regression checks for filter validation with database calls mocked."""

from unittest.mock import Mock, patch

import pytest

from pyseekdb.client.client_base import BaseClient
from pyseekdb.client.collection import Collection
from pyseekdb.client.document_query_builder import build_document_hybrid_expression, doc_matches_where_document
from pyseekdb.client.namespace import Namespace


@pytest.fixture()
def client():
    """Use the SDK implementation with no database attached."""
    with patch.multiple(BaseClient, __abstractmethods__=set()):
        client = BaseClient.__new__(BaseClient)
    client._ensure_connection = Mock()
    client._use_context_manager_for_cursor = Mock(return_value=False)
    client._execute_query_with_cursor = Mock(return_value=[])
    client._execute = Mock()
    client._ns_collection_exists_by_id = Mock(return_value=True)
    client._ns_namespace_exists_by_id = Mock(return_value=True)
    client._resolve_namespace_ltable_id = Mock(return_value=7)
    client._set_session_ns_context = Mock()
    return client


@pytest.fixture(params=["collection", "namespace"])
def records(request, client):
    """Exercise both public delete entry points."""
    collection = Collection(client, "reports", collection_id="coll_1", use_namespace=request.param == "namespace")
    if collection.use_namespace:
        return Namespace(client, collection, "sample", "3")
    return collection


@pytest.mark.parametrize(
    ("filters", "message"),
    [
        pytest.param({"where": {"score": {"$unknown": 2}}}, "Unsupported where operator", id="unknown-operator"),
        pytest.param(
            {"where": {"score": {"$gt": 1, "$unknown": 2}}, "ids": "row_1"},
            "Unsupported where operator",
            id="valid-filter-and-id",
        ),
        pytest.param({"where": {"score": {}}}, "requires at least one operator", id="empty-field"),
        pytest.param({"where": {"$or": [{"score": 1}, {}]}}, "where must be a non-empty", id="empty-branch"),
        pytest.param({"where": {"$and": "invalid"}}, "requires a non-empty list", id="invalid-group"),
        pytest.param({"where": {}, "ids": "row_1"}, "where must be a non-empty", id="empty-where"),
        pytest.param({"where_document": {"$unknown": "text"}}, "Unsupported where_document", id="unknown-document"),
        pytest.param({"where_document": {"$contains": 4}}, "requires a string", id="invalid-document-value"),
        pytest.param({"where_document": []}, "where_document must be a non-empty", id="invalid-document-shape"),
    ],
)
def test_invalid_delete_filter_never_executes_sql(client, records, filters, message):
    with pytest.raises(ValueError, match=message):
        records.delete(**filters)

    client._ensure_connection.assert_not_called()
    client._set_session_ns_context.assert_not_called()
    client._execute.assert_not_called()
    client._execute_query_with_cursor.assert_not_called()


def test_delete_binds_all_valid_filters(client, records):
    records.delete(ids="row_1", where={"score": {"$gte": 5}}, where_document={"$contains": "report"})

    if isinstance(records, Namespace):
        execute = client._ensure_connection.return_value.cursor.return_value.execute
        execute.assert_called_once()
        sql, params = execute.call_args.args
        assert "namespace_id = 3 AND ltable_id = 7" in sql
        assert "JSON_EXTRACT(data_content, '$.metadata.score') >= %s" in sql
    else:
        client._execute_query_with_cursor.assert_called_once()
        _, sql, params, _ = client._execute_query_with_cursor.call_args.args
        assert "_id IN (CAST(%s AS BINARY))" in sql
        assert "JSON_EXTRACT(metadata, '$.score') >= %s" in sql
    assert "AND MATCH(document) AGAINST (%s IN NATURAL LANGUAGE MODE)" in sql
    assert params == ["row_1", 5, "report"]


@pytest.mark.parametrize("method", ["get", "query", "hybrid_search"])
def test_collection_reads_reject_invalid_metadata_filters(client, method):
    collection = Collection(client, "reports")
    where = {"$and": [{"score": 1}, {"score": {"$unknown": 2}}]}
    kwargs = {
        "get": {"where": where},
        "query": {"where": where, "query_embeddings": [0.1, 0.2, 0.3]},
        "hybrid_search": {"query": {"where": where}},
    }

    with pytest.raises(ValueError, match="Unsupported where operator"):
        getattr(collection, method)(**kwargs[method])
    client._execute_query_with_cursor.assert_not_called()


def test_hybrid_search_rejects_invalid_document_filter(client):
    collection = Collection(client, "reports")
    with pytest.raises(ValueError, match="Unsupported where_document operator"):
        collection.hybrid_search(query={"where_document": {"$unknown": "report"}})
    client._ensure_connection.assert_not_called()


def test_hybrid_knn_rejects_document_filter_it_cannot_enforce(client):
    collection = Collection(client, "reports")
    with pytest.raises(ValueError, match=r"knn\.where_document supports"):
        collection.hybrid_search(knn={"query_embeddings": [0.1, 0.2, 0.3], "where_document": {"$regex": "^report"}})
    client._ensure_connection.assert_not_called()


def test_document_group_compiles_and_evaluates_all_subconditions():
    where_document = {"$and": [{"$contains": "report", "$regex": "^draft"}, {"$contains": "summary"}]}
    expression = build_document_hybrid_expression(where_document)

    assert "regexp" in expression["bool"]["must"][0]["bool"]["must"][1]
    assert doc_matches_where_document("draft report summary", where_document)
    assert not doc_matches_where_document("final report summary", where_document)
