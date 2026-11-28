"""Tool tests: the three allowlisted tools and their helpers."""

from __future__ import annotations

import pytest

from quant_research.packet import case_from_dict
from quant_research.tools import (
    ALLOWED_TOOLS,
    answer_draft,
    evidence_check,
    fitting_records,
    research_search,
)
from tests.conftest import record


def _case(**overrides):
    base = {
        "id": "QR-TT",
        "category": "clean",
        "request_text": "What is the Q3 factor decay reading?",
        "requester_id": "REQ-01",
        "requester_name": "Aisha Rahman",
        "domain": "momentum",
        "freshness_target_days": 7,
        "records": [record("RN-MO-01"), record("AP-MO")],
        "notes": [],
        "claims": [],
    }
    base.update(overrides)
    return case_from_dict(base)


def test_allowed_tools_is_exactly_three():
    assert ALLOWED_TOOLS == ("research_search", "evidence_check", "answer_draft")


def test_research_search_returns_the_governed_match():
    matches = research_search(_case())
    assert [m.record.id for m in matches] == ["RN-MO-01"]
    assert matches[0].strategy == "hybrid"
    assert matches[0].source == "RN-MO-01"


def test_research_search_excludes_restricted_records():
    case = _case(
        domain="volatility",
        requester_id="REQ-01",
        records=[record("RN-VO-05"), record("AP-VO")],
    )
    assert research_search(case) == []


def test_research_search_excludes_stale_records():
    case = _case(
        domain="volatility",
        requester_id="REQ-02",
        requester_name="Daniel Okafor",
        freshness_target_days=14,
        records=[record("RN-VO-09"), record("AP-VO")],
    )
    assert research_search(case) == []


def test_research_search_excludes_other_areas():
    case = _case(records=[record("RN-VO-01"), record("AP-MO")])
    assert research_search(case) == []


def test_evidence_check_builds_a_read_only_plan():
    check = evidence_check(_case())
    assert check.approval_id == "AP-MO"
    assert check.safe is True
    assert check.contraindications == []
    assert check.plan is not None
    assert check.plan.read_only is True
    assert check.plan.sources == ["RN-MO-01"]
    assert set(check.retrieval_strategies) == {"keyword", "vector", "hybrid"}


def test_evidence_check_contraindication_on_write_request():
    case = _case(request_text="Update the Q3 factor decay reading.")
    check = evidence_check(case)
    assert check.safe is False
    assert check.plan is None
    assert any("Write operation is contraindicated" in c for c in check.contraindications)


def test_answer_draft_is_draft_only():
    draft = answer_draft(_case(), "RN-MO-01")
    assert draft.status == "draft"
    assert draft.shared is False
    assert draft.sent is False
    assert draft.steward_message.sent is False
    assert draft.answer_id == "RN-MO-01"
    with pytest.raises(ValueError, match="not a confirmed match"):
        answer_draft(_case(), "RN-XX-99")


def test_fitting_records_only_returns_governed():
    fitting = fitting_records("REQ-01", "momentum", 7)
    assert fitting, "at least one momentum record should fit REQ-01"
    assert all(r["domain"] == "momentum" for r in fitting)
    assert all(r["freshness_days"] <= 7 for r in fitting)
    assert all(r["visible_to"] in ("shared", "REQ-01") for r in fitting)
