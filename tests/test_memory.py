"""Session-memory tests: notes, dream trigger, consolidation, summary."""

from __future__ import annotations

from quant_research.memory import DREAM_TRIGGER_NOTES, SessionMemory


def test_note_and_notes_for():
    memory = SessionMemory()
    entry = memory.note("REQ-01", "What is the Q3 factor decay reading?", "QR-001", "momentum")
    assert entry["domain"] == "momentum"
    assert len(memory.notes_for("REQ-01")) == 1
    assert memory.notes_for("REQ-02") == []


def test_needs_dream_triggers_at_three_notes_in_one_area():
    memory = SessionMemory()
    for i in range(DREAM_TRIGGER_NOTES - 1):
        memory.note("REQ-01", f"Question {i} about factor decay.", f"QR-00{i}", "momentum")
    assert memory.needs_dream("REQ-01", "momentum") is False
    memory.note("REQ-01", "One more question about factor decay.", "QR-003", "momentum")
    assert memory.needs_dream("REQ-01", "momentum") is True
    assert memory.needs_dream("REQ-01", "volatility") is False


def test_dream_consolidates_recurring_topics_into_the_wiki():
    memory = SessionMemory()
    memory.note("REQ-01", "What is the Q3 factor decay reading?", "QR-001", "momentum")
    memory.note("REQ-01", "How fast is the factor decay?", "QR-002", "momentum")
    memory.note("REQ-02", "What is the factor decay half-life?", "QR-003", "momentum")
    entries = memory.dream()
    assert entries, "a recurring token should enter the wiki"
    factor = next(e for e in entries if e["topic"] == "factor")
    assert factor["note_count"] == 3
    assert factor["domain"] == "momentum"
    assert memory.wiki_for() == entries


def test_dream_is_idempotent():
    memory = SessionMemory()
    memory.note("REQ-01", "What is the Q3 factor decay reading?", "QR-001", "momentum")
    memory.note("REQ-01", "How fast is the factor decay?", "QR-002", "momentum")
    first = memory.dream()
    second = memory.dream()
    assert first == second
    assert memory.dreams == 2


def test_summary_counts_only():
    memory = SessionMemory()
    memory.note("REQ-01", "What is the Q3 factor decay reading?", "QR-001", "momentum")
    memory.note("REQ-02", "What is the VIX term structure?", "QR-002", "volatility")
    summary = memory.summary()
    assert summary == {"researchers": 2, "notes": 2, "wiki_entries": 0, "dreams": 0}
