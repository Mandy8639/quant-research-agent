"""MCP stdio server for the quant-research agent.

Exactly three tools, all read-only or draft-only:

- ``research_search`` — governed research notes, market summaries,
  papers and code the requester may see, best first, for the case's
  area only. ``strategy`` picks the retrieval ranking: ``hybrid``
  (default), ``keyword`` or ``vector``.
- ``evidence_check`` — the approval chain, fit-gap, risk, approvals,
  and a Pydantic-validated structured retrieval plan plus the
  head-to-head retrieval-strategy comparison. Checks only.
- ``answer_draft`` — an answer draft with the plan, evidence, trace
  summary, and monitoring and pause playbook for a human research-ops
  lead to approve. Draft only.

Run: ``python -m quant_research.mcp_server`` (after ``pip install -e .``).
"""

from __future__ import annotations

from fastmcp import FastMCP

from quant_research.tools import (
    answer_draft as _answer_draft,
    evidence_check as _evidence_check,
    read_case,
    research_search as _research_search,
)

mcp = FastMCP(name="quant-research-agent")


@mcp.tool()
def research_search(case: dict, strategy: str = "hybrid") -> dict:
    """Governed research records the requester may see, best first, for
    the case's area only. Each match cites the record id it came from
    and the retrieval strategy that surfaced it."""
    parsed = read_case(case)
    matches = _research_search(parsed, strategy=strategy)
    return {
        "case_id": parsed.id,
        "strategy": strategy,
        "matches": [
            {
                "record_id": match.record.id,
                "name": match.record.name,
                "kind": match.record.kind,
                "domain": match.record.domain,
                "stage": match.record.facts.get("stage"),
                "eval_score_pct": match.record.facts.get("eval_score_pct"),
                "accuracy_pct": match.record.facts.get("accuracy_pct"),
                "freshness_days": match.record.freshness_days,
                "score": match.score,
                "source": match.source,
            }
            for match in matches
        ],
    }


@mcp.tool()
def evidence_check(case: dict) -> dict:
    """The approval chain, fit-gap, risk, approvals, and a
    Pydantic-validated structured retrieval plan plus the head-to-head
    retrieval-strategy comparison. Checks only: it changes no system
    and sends nothing."""
    parsed = read_case(case)
    check = _evidence_check(parsed)
    return {
        "case_id": parsed.id,
        "approval_id": check.approval_id,
        "approval_name": check.approval_name,
        "contraindications": check.contraindications,
        "safe": check.safe,
        "plan": check.plan.model_dump() if check.plan is not None else None,
        "retrieval_strategies": check.retrieval_strategies,
    }


@mcp.tool()
def answer_draft(case: dict, answer_id: str) -> dict:
    """Draft an answer with the plan, evidence, trace summary, and
    monitoring and pause playbook for one matching record. Draft only:
    it publishes no answer, applies no production change, rolls nothing
    back, and messages no research-ops lead."""
    parsed = read_case(case)
    draft = _answer_draft(parsed, answer_id)
    return {
        "case_id": parsed.id,
        "answer_id": draft.answer_id,
        "domain": draft.domain,
        "requester_id": draft.requester_id,
        "summary": draft.summary,
        "plan": draft.plan.model_dump() if draft.plan is not None else None,
        "approval_id": draft.approval_id,
        "steps": draft.steps,
        "retrieval_strategies": draft.retrieval_strategies,
        "steward_message": {
            "to_steward": draft.steward_message.to_steward,
            "to_requester_id": draft.steward_message.to_requester_id,
            "purpose": draft.steward_message.purpose,
            "subject": draft.steward_message.subject,
            "body": draft.steward_message.body,
            "sent": draft.steward_message.sent,
        },
        "status": draft.status,
        "shared": draft.shared,
        "sent": draft.sent,
    }


if __name__ == "__main__":
    mcp.run()
