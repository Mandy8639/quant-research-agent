"""The three allowlisted tools. Nothing else may touch a case.

1. research_search — governed research notes, market summaries,
   papers and code the requester may see, best first, for the case's
   area only. Retrieval runs over the local corpus inside it as its
   evidence step (``retrieval.search_all``, a helper, not a tool):
   keyword, vector (deterministic hash embedding) and hybrid (RRF)
   strategies are compared head-to-head, so the draft is the only
   place a retrieval strategy can be cited from.
2. evidence_check — the governed evidence check: an allowlist-validated,
   read-only retrieval plan over the matched record, plus a
   Pydantic-validated structured plan. Checks only: it changes no
   system and sends nothing. The plan is a draft over the allowlisted
   source, never executed against a real catalog.
3. answer_draft — an answer draft with the plan, evidence, trace
   summary, and monitoring and pause playbook, for a human
   research-ops lead to approve. Draft only: it never publishes an
   answer, never applies a production change, never rolls anything
   back, and never messages a research-ops lead.

The retrieval comparison and the eval search are helpers of the tools,
not a fourth tool: keeping the tool surface at three keeps the evidence
attached to the thing being approved.
"""

from __future__ import annotations

from dataclasses import dataclass

from pydantic import BaseModel, Field

from quant_research import guardrail, retrieval
from quant_research.inventory import APPROVALS, EVALS, RECORDS
from quant_research.packet import (
    Case,
    Record,
    case_from_dict,
    record_from_dict,
    record_to_dict,
)

ALLOWED_TOOLS = (
    "research_search",
    "evidence_check",
    "answer_draft",
)

MESSAGE_PURPOSES = (
    "request_approval",
    "request_info",
    "escalation_notice",
)

# Request words that mark a write intent. The agent's role is read-only:
# a request asking for a write is a contraindication, not a query plan.
WRITE_KEYWORDS = (
    "update",
    "delete",
    "insert",
    "drop table",
    "truncate",
    "alter",
    "create table",
    "modify",
    "write to",
    "deploy to production",
    "trade live",
    "execute trade",
    "place order",
    "transfer capital",
)

# Request words mapped to the query kind they ask about. Every value is
# a valid RetrievalPlan kind — a keyword must never map to a kind that
# does not exist.
CHANGE_KEYWORDS = {
    "how many": "aggregate",
    "total": "aggregate",
    "average": "aggregate",
    "list": "select",
    "show": "select",
    "which": "select",
    "find": "lookup",
    "lookup": "lookup",
    "compare": "join",
    "versus": "join",
    "status": "report",
    "report": "report",
}


@dataclass(frozen=True)
class AssetMatch:
    """One governed record that can satisfy the case, with its source."""

    record: Record
    source: str
    score: float
    strategy: str


@dataclass(frozen=True)
class EvalRecord:
    """One eval / monitoring record from the local corpus."""

    id: str
    name: str
    change_type: str
    complexity: int
    tested: bool
    agent: str


class RetrievalPlan(BaseModel):
    """A structured retrieval plan. Pydantic-validated: ranges are
    enforced here, and the agent only ever plans around an eval the eval
    search returned for this record. ``sources`` are allowlisted record
    ids (a note, market summary, paper or code record); the plan is a
    draft over them."""

    plan_id: str
    plan_name: str
    kind: str = Field(pattern="^(select|aggregate|join|lookup|report)$")
    sources: list[str] = Field(min_length=1)
    columns: int = Field(ge=1, le=20)
    filters: int = Field(ge=0, le=10)
    risk: str = Field(pattern="^(low|moderate|high)$")
    max_rows: int = Field(ge=1, le=10000)
    read_only: bool = True


@dataclass(frozen=True)
class EvidenceCheck:
    """The result of evidence_check. Check only: it changes no system
    and sends nothing. ``plan`` is None when the request is
    contraindicated or no safe eval exists. ``retrieval_strategies``
    shows which record each retrieval strategy surfaced first — the
    context-engineering evidence that travels with the check."""

    approval_id: str
    approval_name: str
    contraindications: list[str]
    safe: bool
    plan: RetrievalPlan | None
    retrieval_strategies: dict


@dataclass(frozen=True)
class Draft:
    """A drafted message to the record's research-ops lead. ``sent`` is
    always False: it sends nothing."""

    to_steward: str
    to_requester_id: str
    purpose: str
    subject: str
    body: str
    sent: bool = False


@dataclass(frozen=True)
class AnswerDraft:
    """A drafted answer plus monitoring and pause playbook. Status is
    always 'draft': it publishes no answer, applies no production
    change, rolls nothing back, and messages no research-ops lead.

    ``shared`` and ``sent`` are always False on the draft itself —
    only human confirmations (gates 1 and 2) may flip them on the agent
    result. The draft cites corpus evidence only, and any production
    change, live-trading risk or red-flag signal pauses the run
    before a draft is ever built.
    """

    answer_id: str
    domain: str
    requester_id: str
    summary: str
    plan: RetrievalPlan | None
    approval_id: str
    steps: list[str]
    steward_message: Draft
    retrieval_strategies: dict
    status: str = "draft"
    shared: bool = False
    sent: bool = False


def _governed(record: Record, case: Case) -> bool:
    """The governance filter: a record is usable only when every fact
    is known and passes. Unknown facts exclude the record (G3) rather
    than being guessed."""
    if record.kind not in ("note", "market", "paper", "code"):
        return False
    if record.visible_to not in ("shared", case.requester_id):
        return False
    if record.domain != case.domain:
        return False
    if record.duplicate_of is not None:
        return False
    if record.schema is None or record.freshness_days is None:
        return False
    if record.freshness_days > guardrail.DOMAIN_MAX_STALENESS[record.domain]:
        return False
    if record.freshness_days > case.freshness_target_days:
        return False
    return True


def research_search(case: Case, strategy: str = "hybrid") -> list[AssetMatch]:
    """Tool 1: governed research records that can satisfy the case,
    best first by the chosen retrieval strategy.

    Retrieval runs over the case's own records (the governed shortlist),
    then the governance filter applies. A record matches only when it
    is a note, market summary, paper or code record, visible to the
    case's requester (per-researcher isolation), its area matches
    (per-area isolation), its schema and freshness are known, and its
    freshness is within its area's ceiling and the case's target.
    """
    corpus = [record_to_dict(record) for record in case.records]
    ranked = retrieval.search_all(case.request_text, strategy, corpus)
    matches = []
    for data, score in ranked:
        record = record_from_dict(data)
        if not _governed(record, case):
            continue
        matches.append(
            AssetMatch(record=record, source=record.id, score=round(score, 4), strategy=strategy)
        )
    return matches


def eval_search(case: Case, asset: Record) -> list[EvalRecord]:
    """Eval search over the local corpus (helper, not a tool).

    Eval records are matched by change-type keywords in the request;
    with no keyword every eval on the asset is a candidate. Untested
    eval records are excluded for an asset whose restrictions forbid
    them. The search never invents an eval: it returns only rows from
    the corpus.
    """
    request = case.request_text.lower()
    wanted = {ctype for word, ctype in CHANGE_KEYWORDS.items() if word in request}
    untested_forbidden = any("untested" in r.lower() for r in asset.restrictions)
    results = []
    for data in EVALS:
        facts = data["facts"]
        if facts["agent"] != asset.id:
            continue
        if wanted and facts["change_type"] not in wanted:
            continue
        if untested_forbidden and not facts["tested"]:
            continue
        results.append(
            EvalRecord(
                id=data["id"],
                name=data["name"],
                change_type=facts["change_type"],
                complexity=facts["complexity"],
                tested=facts["tested"],
                agent=facts["agent"],
            )
        )
    results.sort(key=lambda record: (record.complexity, record.id))
    return results


def _approval_for_domain(case: Case) -> dict | None:
    """The approval record in the case for the case's area, if any."""
    for record in case.records:
        if record.kind == "approval" and record.domain == case.domain:
            return {
                "id": record.id,
                "name": record.name,
                "facts": record.facts,
            }
    return None


def _retrieval_strategies(case: Case) -> dict:
    """Which record each retrieval strategy surfaced first (governed).

    The context-engineering evidence: the same governed shortlist,
    ranked three ways. A strategy that surfaces nothing governed
    reports None.
    """
    strategies: dict = {}
    for strategy in retrieval.STRATEGIES:
        matches = research_search(case, strategy=strategy)
        if matches:
            strategies[strategy] = {
                "record_id": matches[0].record.id,
                "score": matches[0].score,
            }
        else:
            strategies[strategy] = {"record_id": None, "score": None}
    return strategies


def evidence_check(case: Case) -> EvidenceCheck:
    """Tool 2: the governed evidence check — an allowlist-validated,
    read-only retrieval plan and a Pydantic-validated structured plan.

    The check runs only on a case with a matching governed record. It
    checks only: it changes no system and sends nothing. A request
    that asks for a write the agent's read-only role forbids is a
    contraindication, and the plan is withheld.
    """
    matches = research_search(case)
    if not matches:
        raise ValueError("no governed record matches this case")
    asset = matches[0].record
    approval = _approval_for_domain(case)
    if approval is None:
        defaults = [a for a in APPROVALS if a["domain"] == case.domain]
        if not defaults:
            raise ValueError(f"no approval chain for domain {case.domain!r}")
        approval = {"id": defaults[0]["id"], "name": defaults[0]["name"], "facts": {}}
    request = case.request_text.lower()
    contraindications = []
    if any(keyword in request for keyword in WRITE_KEYWORDS):
        for restriction in asset.restrictions:
            if "read-only" in restriction.lower():
                contraindications.append(f"Write operation is contraindicated: {restriction}.")
    plan = None
    if not contraindications:
        dependencies = eval_search(case, asset)
        if dependencies:
            best = dependencies[0]
            coverage = asset.facts.get("test_coverage_pct") or 0
            risk = "low" if coverage >= 90 else "moderate" if coverage >= 80 else "high"
            plan = RetrievalPlan(
                plan_id=f"EV-{asset.id}",
                plan_name=f"{best.change_type.title()} {best.name} over {asset.name}",
                kind=best.change_type,
                sources=[asset.id],
                columns=4 + best.complexity,
                filters=1 + best.complexity,
                risk=risk,
                max_rows=1000,
                read_only=True,
            )
    return EvidenceCheck(
        approval_id=approval["id"],
        approval_name=approval["name"],
        contraindications=contraindications,
        safe=not contraindications,
        plan=plan,
        retrieval_strategies=_retrieval_strategies(case),
    )


def steward_message(case: Case, asset: Record, purpose: str) -> Draft:
    """Build a message draft to the asset's research-ops lead. It is never sent.

    The body cites corpus facts only — never a fact the corpus does
    not know — and any sensitive data quoted from the record is redacted
    before the draft leaves the corpus (G3).
    """
    if purpose not in MESSAGE_PURPOSES:
        raise ValueError(f"unknown message purpose: {purpose!r}")
    description = guardrail.redact_pii(asset.description)
    if purpose == "request_approval":
        subject = f"Answer draft to approve — {asset.name} ({asset.id})"
        body = (
            f"Hello {asset.owner}, please review this answer draft for "
            f"{case.requester_name} ('{case.request_text}'). "
            f"Corpus note: {description} The draft changes no system until "
            "you confirm it — nothing is published until a second "
            "confirmation. "
            f"Freshness target: {case.freshness_target_days}d."
        )
    elif purpose == "request_info":
        subject = f"More information needed — {asset.name} ({asset.id})"
        body = (
            f"Hello {asset.owner}, we need one more detail to draft an "
            f"answer for {case.requester_name} ('{case.request_text}'). "
            f"Corpus note: {description} Could you confirm which approval "
            "chain this should follow?"
        )
    else:  # escalation_notice
        subject = f"Escalation — {asset.name} ({asset.id})"
        body = (
            f"Hello {asset.owner}, {asset.id} ({asset.name}) has been "
            "escalated to a human research-ops lead for review. "
            f"Corpus note: {description} We will update you once they have "
            "looked at it."
        )
    return Draft(
        to_steward=asset.owner,
        to_requester_id=case.requester_id,
        purpose=purpose,
        subject=subject,
        body=body,
    )


def answer_draft(case: Case, answer_id: str) -> AnswerDraft:
    """Tool 3: draft an answer with the retrieval plan, evidence, trace
    summary, and monitoring and pause playbook for one matching asset.

    The draft is a draft: it publishes no answer, applies no production
    change, rolls nothing back, and messages no research-ops lead. Only
    an asset returned by research_search may be drafted. The structured
    retrieval plan travels inside the draft (built by evidence_check),
    and the steward message travels inside the draft too.
    """
    matches = {match.record.id: match for match in research_search(case)}
    if answer_id not in matches:
        raise ValueError(f"asset {answer_id!r} is not a confirmed match for this case")
    asset = matches[answer_id].record
    check = evidence_check(case)
    steps = [
        f"Answer the request with the governed record {asset.id} "
        f"({asset.name}): {asset.facts.get('daily_queries')} queries/day, "
        f"eval score {asset.facts.get('eval_score_pct')}%, "
        f"accuracy {asset.facts.get('accuracy_pct')}%, "
        f"p95 latency {asset.facts.get('latency_ms_p95')}ms.",
    ]
    if check.plan is not None:
        steps.append(
            f"Structured retrieval plan (Pydantic-validated): "
            f"{check.plan.plan_name} ({check.plan.plan_id}), "
            f"kind {check.plan.kind}, {check.plan.columns} columns, "
            f"{check.plan.filters} filters, {check.plan.risk} risk, "
            f"max {check.plan.max_rows} rows, read-only."
        )
    steps.append(f"Approval chain followed: {check.approval_name} ({check.approval_id}).")
    steps.append(
        "Retrieval strategies compared (hybrid surfaced this record; "
        "keyword and vector ranks are in the evidence check): the draft "
        "cites only the record the governed search returned."
    )
    steps.append(
        "Monitoring and pause playbook draft: accuracy drift watch, "
        "regression vs the previous eval run, failure-mode breakdown, "
        "exception queue handling, and the status report, for the "
        "research-ops lead to adapt."
    )
    if asset.requires:
        steps.append(f"Pre-publish step (human): {asset.requires}")
    steps.append(
        "Research-ops lead confirmation required before sharing the answer, "
        "and a second confirmation before any publish, pause, or lead "
        "message."
    )
    summary = guardrail.redact_pii(asset.description)
    return AnswerDraft(
        answer_id=asset.id,
        domain=asset.domain,
        requester_id=case.requester_id,
        summary=summary,
        plan=check.plan,
        approval_id=check.approval_id,
        steps=steps,
        steward_message=steward_message(case, asset, "request_approval"),
        retrieval_strategies=check.retrieval_strategies,
    )


def read_case(data: dict) -> Case:
    """Load and validate a case. Raises ValueError if malformed."""
    return case_from_dict(data)


def record_by_id(record_id: str) -> Record:
    """Look a corpus record up by id (for tests and the MCP server)."""
    for data in RECORDS:
        if data["id"] == record_id:
            return record_from_dict(data)
    raise ValueError(f"unknown record: {record_id!r}")


def fitting_records(requester_id: str, domain: str, freshness_target_days: int) -> list[dict]:
    """Records that can satisfy a request, with every fact known."""
    case = case_from_dict(
        {
            "id": "QR-FIT",
            "category": "clean",
            "requester_id": requester_id,
            "requester_name": "fit check",
            "request_text": "fit check",
            "domain": domain,
            "freshness_target_days": freshness_target_days,
            "records": [
                {
                    **r,
                    "schema": None if r.get("schema") is None else [dict(c) for c in r["schema"]],
                }
                for r in RECORDS
            ],
        }
    )
    return [record_to_dict(m.record) for m in research_search(case)]
