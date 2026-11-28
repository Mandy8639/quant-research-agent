"""MCP tests: exactly three tools, server name, draft-only behaviour."""

from __future__ import annotations

import asyncio

import pytest

from quant_research import mcp_server
from quant_research.mcp_server import answer_draft, evidence_check, research_search
from tests.conftest import record


def _case():
    return {
        "id": "QR-TM",
        "category": "clean",
        "request_text": "What is the Q3 factor decay reading?",
        "requester_id": "REQ-01",
        "requester_name": "Aisha Rahman",
        "domain": "momentum",
        "freshness_target_days": 7,
        "records": [record("RN-MO-01"), record("AP-MO")],
        "notes": [{"text": "Research-ops note: RN-MO-01 is current.", "source": "RN-MO-01"}],
        "claims": [{"text": "RN-MO-01 is a governed record.", "source": "RN-MO-01"}],
        "required_evidence": ["RN-MO-01:schema", "RN-MO-01:freshness"],
    }


def test_server_has_exactly_three_tools():
    from fastmcp import Client

    async def _list():
        async with Client(mcp_server.mcp) as client:
            return await client.list_tools()

    tools = asyncio.run(_list())
    names = sorted(tool.name for tool in tools)
    assert names == ["answer_draft", "evidence_check", "research_search"]


def test_server_name():
    assert mcp_server.mcp.name == "quant-research-agent"


def test_research_search_tool_returns_governed_matches():
    result = research_search(_case())
    assert result["case_id"] == "QR-TM"
    assert result["strategy"] == "hybrid"
    assert [m["record_id"] for m in result["matches"]] == ["RN-MO-01"]
    assert result["matches"][0]["source"] == "RN-MO-01"


def test_research_search_tool_strategy_kwarg():
    result = research_search(_case(), strategy="keyword")
    assert result["strategy"] == "keyword"
    assert [m["record_id"] for m in result["matches"]] == ["RN-MO-01"]


def test_evidence_check_tool_returns_plan_and_strategies():
    result = evidence_check(_case())
    assert result["approval_id"] == "AP-MO"
    assert result["safe"] is True
    assert result["contraindications"] == []
    assert result["plan"] is not None
    assert result["plan"]["read_only"] is True
    assert set(result["retrieval_strategies"]) == {"keyword", "vector", "hybrid"}


def test_answer_draft_tool_is_draft_only():
    result = answer_draft(_case(), "RN-MO-01")
    assert result["status"] == "draft"
    assert result["shared"] is False
    assert result["sent"] is False
    assert result["steward_message"]["sent"] is False
    assert "RN-MO-01" in result["summary"] or "factor decay" in result["summary"]
    with pytest.raises(ValueError, match="not a confirmed match"):
        answer_draft(_case(), "RN-XX-99")
