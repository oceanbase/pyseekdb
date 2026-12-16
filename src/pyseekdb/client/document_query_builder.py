"""Build hybrid-search and SQL document filter expressions from ``where_document``."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from .filters import FilterBuilder

_DOCUMENT_FIELD = "document"
_SCORING_LEAF_KEYS = frozenset({"query_string", "match", "multi_match", "match_phrase"})
# Lucene query_string reserved characters (Elasticsearch-style).
_QUERY_STRING_RESERVED_RE = re.compile(r'([+\-=&|><!(){}\[\]^"~*?:\\/])')


def _escape_query_string_term(text: str) -> str:
    """Escape Lucene ``query_string`` syntax characters in a user term."""
    return _QUERY_STRING_RESERVED_RE.sub(r"\\\1", text)


def _is_atomic_query_string_term(text: str) -> bool:
    """Return whether *text* is a single token safe for fast-path ``$and``/``$or`` joining."""
    if not text or re.search(r"\s", text):
        return False
    return _QUERY_STRING_RESERVED_RE.search(text) is None


def _query_string_contains(query: str, *, boost: float | None = None) -> dict[str, Any]:
    """Build a ``query_string`` leaf for document full-text match."""
    body: dict[str, Any] = {
        "fields": [_DOCUMENT_FIELD],
        "query": _escape_query_string_term(query),
    }
    if boost is not None:
        body["boost"] = boost
    return {"query_string": body}


def _regexp_document(pattern: str, *, boost: float | None = None) -> dict[str, Any]:
    """Build a regexp leaf on the document column."""
    body: dict[str, Any] = {"value": pattern}
    if boost is not None:
        body["boost"] = boost
    return {"regexp": {_DOCUMENT_FIELD: body}}


def build_document_hybrid_expression(
    where_document: dict[str, Any] | str | None,
    *,
    boost: float | None = None,
) -> dict[str, Any] | None:
    """
    Recursively translate ``where_document`` into a hybrid_search document expression.

    Supports ``$contains``, ``$not_contains``, ``$regex``, ``$and``, ``$or`` and nesting.
    """
    if isinstance(where_document, str):
        return _query_string_contains(where_document, boost=boost)

    if where_document is None or (isinstance(where_document, dict) and not where_document):
        return None

    FilterBuilder.validate_document_filter(where_document)
    return _build_document_expression(where_document, boost=boost)


def _build_document_expression(where_document: dict[str, Any], *, boost: float | None) -> dict[str, Any]:
    parts = [_build_document_operator(op, value, boost=boost) for op, value in where_document.items()]
    return parts[0] if len(parts) == 1 else {"bool": {"must": parts}}


def _build_document_operator(operator: str, value: Any, *, boost: float | None) -> dict[str, Any]:
    if operator == "$contains":
        return _query_string_contains(value, boost=boost)
    if operator == "$not_contains":
        return {"bool": {"must_not": [_query_string_contains(value, boost=boost)]}}
    if operator == "$regex":
        return _regexp_document(value, boost=boost)
    if operator in FilterBuilder.GROUP_OPS:
        return _combine_document_bool(value, combiner=operator.removeprefix("$"), boost=boost)
    raise ValueError(f"Unsupported where_document operator {operator!r}")


def _contains_operator(where_document: dict[str, Any] | str, operator: str) -> bool:
    """Return whether *operator* appears anywhere in a where_document tree."""
    if isinstance(where_document, str):
        return False
    if not isinstance(where_document, dict):
        return False
    if operator in where_document:
        return True
    for key in ("$and", "$or"):
        children = where_document.get(key)
        if isinstance(children, (list, tuple)):
            for child in children:
                if _contains_operator(child, operator):
                    return True
    return False


def where_document_knn_prefilterable(where_document: dict[str, Any] | str | None) -> bool:
    """
    Whether *where_document* can be enforced via ``knn.filter`` on OceanBase.

    Negative predicates (``$not_contains``) and ``$regex`` are not supported inside
    knn filters and must be applied as SDK post-filters instead.
    """
    if where_document is None:
        return False
    if not isinstance(where_document, str) and not (isinstance(where_document, dict) and not where_document):
        FilterBuilder.validate_document_filter(where_document)
    if _contains_operator(where_document, "$not_contains"):
        return False
    return not _contains_operator(where_document, "$regex")


def doc_matches_where_document(document: str, where_document: dict[str, Any] | str) -> bool:
    """Evaluate a where_document predicate against a single document string."""
    text = document.lower()
    if isinstance(where_document, str):
        return where_document.lower() in text

    for operator, value in where_document.items():
        if operator == "$contains":
            matches = value.lower() in text
        elif operator == "$not_contains":
            matches = value.lower() not in text
        elif operator == "$regex":
            matches = re.search(value, document) is not None
        elif operator == "$and":
            matches = all(doc_matches_where_document(document, sub) for sub in value)
        elif operator == "$or":
            matches = any(doc_matches_where_document(document, sub) for sub in value)
        else:
            raise ValueError(f"Unsupported where_document operator {operator!r}")
        if not matches:
            return False
    return True


def _combine_document_bool(
    conditions: Sequence[dict[str, Any]],
    *,
    combiner: str,
    boost: float | None,
) -> dict[str, Any]:
    """Combine child ``where_document`` clauses with AND or OR."""
    if combiner == "and":
        if all(len(c) == 1 and "$contains" in c and _is_atomic_query_string_term(c["$contains"]) for c in conditions):
            queries = [c["$contains"] for c in conditions]
            body: dict[str, Any] = {
                "fields": [_DOCUMENT_FIELD],
                "query": " ".join(_escape_query_string_term(q) for q in queries),
                "default_operator": "and",
            }
            if boost is not None:
                body["boost"] = boost
            return {"query_string": body}

        if all(len(c) == 1 and "$not_contains" in c for c in conditions):
            return {
                "bool": {
                    "must_not": [_query_string_contains(c["$not_contains"], boost=boost) for c in conditions],
                    "filter": [{"exists": {"field": _DOCUMENT_FIELD}}],
                }
            }

    if combiner == "or" and all(
        len(c) == 1 and "$contains" in c and _is_atomic_query_string_term(c["$contains"]) for c in conditions
    ):
        queries = [c["$contains"] for c in conditions]
        body: dict[str, Any] = {
            "fields": [_DOCUMENT_FIELD],
            "query": " ".join(_escape_query_string_term(q) for q in queries),
            "default_operator": "or",
        }
        if boost is not None:
            body["boost"] = boost
        return {"query_string": body}

    child_exprs = [_build_document_expression(condition, boost=boost) for condition in conditions]

    if combiner == "and":
        must: list[dict[str, Any]] = []
        must_not: list[dict[str, Any]] = []
        for expr in child_exprs:
            neg = _pure_must_not_clauses(expr)
            if neg is not None:
                must_not.extend(neg)
            else:
                must.append(expr)
        bool_q: dict[str, Any] = {}
        if must:
            bool_q["must"] = must
        if must_not:
            bool_q["must_not"] = must_not
            if not must:
                bool_q["filter"] = [{"exists": {"field": _DOCUMENT_FIELD}}]
        return {"bool": bool_q}

    return {
        "bool": {
            "should": child_exprs,
            "minimum_should_match": 1,
        }
    }


def _pure_must_not_clauses(expr: dict[str, Any] | None) -> list[dict[str, Any]] | None:
    """Return inner ``must_not`` leaves when *expr* is a pure negation bool."""
    if not isinstance(expr, dict) or set(expr.keys()) != {"bool"}:
        return None
    bool_node = expr.get("bool")
    if not isinstance(bool_node, dict) or set(bool_node.keys()) != {"must_not"}:
        return None
    clauses = bool_node.get("must_not")
    if not isinstance(clauses, list):
        return None
    return clauses


def document_expr_as_knn_filter(doc_expr: dict[str, Any] | None) -> dict[str, Any] | None:
    """
    Wrap a document expression for use inside ``knn.filter``.

    Scoring leaves (``query_string`` / ``match``) are wrapped in a non-scoring bool.
    Pure ``must_not`` bools gain a permissive positive ``filter`` leaf (OB requirement).
    """
    if doc_expr is None:
        return None

    if "bool" in doc_expr:
        bool_node = dict(doc_expr["bool"])
        must_not = bool_node.get("must_not")
        if must_not and not bool_node.get("must") and not bool_node.get("filter"):
            bool_node.setdefault("filter", [{"exists": {"field": _DOCUMENT_FIELD}}])
        return {"bool": bool_node}

    if _SCORING_LEAF_KEYS & doc_expr.keys():
        return {"bool": {"must": [doc_expr]}}

    return doc_expr
