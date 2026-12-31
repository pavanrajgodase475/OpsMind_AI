from types import SimpleNamespace

from backend.services.retrieval_service import (
    _normalize_content,
    _deduplicate_search_results,
)


def make_result(chunk_id, content):
    chunk = SimpleNamespace(
        id=chunk_id,
        content=content,
    )
    return (chunk,)


def test_normalize_content_removes_extra_whitespace():
    content = "  OpsMind   AI \n Enterprise  "

    result = _normalize_content(content)

    assert result == "opsmind ai enterprise"


def test_normalize_content_ignores_letter_case():
    first = _normalize_content("Enterprise Operations")
    second = _normalize_content("ENTERPRISE OPERATIONS")

    assert first == second


def test_deduplication_removes_identical_content():
    results = [
        make_result(1, "Office expenses report"),
        make_result(2, "Office expenses report"),
        make_result(3, "Electricity expenses report"),
    ]

    unique_results = _deduplicate_search_results(results)

    assert len(unique_results) == 2
    assert unique_results[0][0].id == 1
    assert unique_results[1][0].id == 3


def test_deduplication_handles_whitespace_and_case():
    results = [
        make_result(1, "Software subscriptions"),
        make_result(2, " SOFTWARE   SUBSCRIPTIONS "),
    ]

    unique_results = _deduplicate_search_results(results)

    assert len(unique_results) == 1
    assert unique_results[0][0].id == 1


def test_deduplication_ignores_empty_content():
    results = [
        make_result(1, ""),
        make_result(2, "   "),
        make_result(3, "Valid report content"),
    ]

    unique_results = _deduplicate_search_results(results)

    assert len(unique_results) == 1
    assert unique_results[0][0].id == 3