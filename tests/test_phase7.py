"""Tests for Phase 7 — Tiny Streamlit UI (app/ui.py)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from groww_faq.cli import main as cli_main
from groww_faq.config import ROOT
from groww_faq.generation import service

APP_PATH = ROOT / "app" / "ui.py"

WELCOME = "Hi! Ask me factual questions about HDFC Mutual Fund schemes."
TITLE = "Groww Mutual Fund FAQ Assistant"
DISCLAIMER = "Facts-only. No investment advice."
EXAMPLES = [
    "What is the expense ratio of HDFC Large Cap Fund Direct Growth?",
    "What is the lock-in period for HDFC ELSS Tax Saver Fund Direct Plan Growth?",
    "What is the minimum SIP for HDFC Mid Cap Fund Direct Growth?",
]
LARGE_URL = "https://groww.in/mutual-funds/hdfc-large-cap-fund-direct-growth"
FACTUAL_RENDERED = (
    "HDFC Large Cap Fund Direct Growth has an expense ratio of 1.00%. "
    f"[Source]({LARGE_URL})\n\nLast updated from sources: 2026-12-25"
)


def _new_app() -> AppTest:
    at = AppTest.from_file(str(APP_PATH), default_timeout=20)
    at.run()
    assert not at.exception
    return at


def _all_markdown(at: AppTest) -> str:
    return "\n".join(str(item.value) for item in at.markdown)


def test_ui_shows_welcome_three_examples_input_and_persistent_disclaimer(monkeypatch):
    # No service call is needed just to render the initial screen.
    def fail_if_called(question: str):
        raise AssertionError(f"answer_question should not run on initial render: {question}")

    monkeypatch.setattr(service, "answer_question", fail_if_called)

    at = _new_app()
    assert [title.value for title in at.title] == []
    assert WELCOME in _all_markdown(at)
    assert [button.label for button in at.button] == EXAMPLES
    assert len(at.chat_input) == 1
    assert at.caption[-1].value == DISCLAIMER
    # No PII-specific widgets/fields are present.
    labels = " ".join(str(button.label) for button in at.button)
    for word in ("PAN", "Aadhaar", "OTP", "account number", "email", "phone"):
        assert word.lower() not in labels.lower()


def test_example_button_answers_once_and_renders_citation_and_last_updated(monkeypatch):
    calls: list[str] = []

    def fake_answer(question: str):
        calls.append(question)
        return service.Answer(
            route="answer",
            body="HDFC Large Cap Fund Direct Growth has an expense ratio of 1.00%.",
            rendered=FACTUAL_RENDERED,
            citation_url=LARGE_URL,
            last_updated="2026-12-25",
            intent="factual",
        )

    monkeypatch.setattr(service, "answer_question", fake_answer)

    at = _new_app()
    at.button[0].click().run()
    assert not at.exception
    assert calls == [EXAMPLES[0]]
    rendered_markdown = _all_markdown(at)
    assert FACTUAL_RENDERED in rendered_markdown
    assert EXAMPLES[0] in rendered_markdown  # user question echoed in chat
    assert rendered_markdown.count("https://") == 1
    assert "Last updated from sources: 2026-12-25" in rendered_markdown
    assert at.caption[-1].value == DISCLAIMER

    # Re-running the app must not re-answer or append duplicate records.
    at.run()
    assert not at.exception
    assert calls == [EXAMPLES[0]]
    assert _all_markdown(at).count("https://") == 1

    # Clicking another example replaces the displayed answer.
    def second_answer(question: str):
        calls.append(question)
        return service.Answer(
            route="refusal",
            body="Facts-only refusal.",
            rendered="Facts-only refusal. Facts-only. No investment advice.",
            intent="out_of_scope",
            refusal_kind="out_of_scope",
        )

    monkeypatch.setattr(service, "answer_question", second_answer)
    at.button[1].click().run()
    assert not at.exception
    assert calls == [EXAMPLES[0], EXAMPLES[1]]
    rendered_markdown = _all_markdown(at)
    assert "Facts-only refusal." in rendered_markdown
    assert EXAMPLES[1] in rendered_markdown
    assert "expense ratio of 1.00%" in rendered_markdown
    assert rendered_markdown.count(EXAMPLES[0]) == 1


def test_chat_input_refusal_is_rendered_clearly(monkeypatch):
    calls: list[str] = []
    refusal = (
        "I'm a facts-only assistant for the listed HDFC Mutual Fund schemes. "
        "Try asking about expense ratio, exit load, minimum SIP, lock-in, "
        "riskometer, or benchmark. Facts-only. No investment advice."
    )

    def fake_answer(question: str):
        calls.append(question)
        return service.Answer(
            route="refusal",
            body=refusal,
            rendered=refusal,
            intent="out_of_scope",
            refusal_kind="out_of_scope",
        )

    monkeypatch.setattr(service, "answer_question", fake_answer)

    at = _new_app()
    at.chat_input[0].set_value("Tell me a joke").run()
    assert not at.exception
    assert calls == ["Tell me a joke"]
    markdown = _all_markdown(at)
    assert "Tell me a joke" in markdown
    assert refusal in markdown
    assert "https://" not in markdown  # no fabricated citation for out-of-scope
    assert "Last updated from sources:" not in markdown


def test_pii_question_is_not_echoed_or_retained_in_ui_state(monkeypatch):
    raw_question = "My PAN is ABCDE1234F, check my account"
    pii_body = (
        "Please don't share PAN, Aadhaar, account numbers, OTPs, emails, or phone "
        "— I can't accept or store them. I can answer factual questions about the "
        "listed HDFC Mutual Fund schemes using official Groww pages."
    )
    calls: list[str] = []

    def fake_answer(question: str):
        calls.append(question)
        return service.Answer(
            route="pii_refusal",
            body=pii_body,
            rendered=pii_body,
            intent="pii",
            refusal_kind="pii",
        )

    monkeypatch.setattr(service, "answer_question", fake_answer)

    at = _new_app()
    at.chat_input[0].set_value(raw_question).run()
    assert not at.exception
    assert calls == [raw_question]
    markdown = _all_markdown(at)
    assert pii_body in markdown
    assert "withheld" in markdown
    assert "ABCDE1234F" not in markdown
    assert raw_question not in markdown
    assert "ABCDE1234F" not in str(at.session_state["last_question"])
    assert at.session_state["last_question"] == (
        "This message was withheld because it contained personal identifiers."
    )
    assert at.caption[-1].value == DISCLAIMER


def test_service_error_shows_clear_message_and_keeps_disclaimer(monkeypatch):
    def failing_answer(question: str):
        raise RuntimeError(
            "ChromaDB store not found. Run ingestion first: python -m groww_faq.cli ingest"
        )

    monkeypatch.setattr(service, "answer_question", failing_answer)

    at = _new_app()
    at.chat_input[0].set_value("What is the expense ratio?").run()
    assert not at.exception
    assert len(at.error) == 1
    assert "ChromaDB store not found" in at.error[0].value
    assert "python -m groww_faq.cli ingest" in at.info[0].value
    assert at.session_state["last_question"] == ""
    assert at.caption[-1].value == DISCLAIMER


def test_cli_ui_command_launches_app_ui(monkeypatch):
    import streamlit.web.cli as stcli

    captured: dict[str, list[str]] = {}

    def fake_streamlit_main() -> int:
        captured["argv"] = list(sys.argv)
        return 0

    monkeypatch.setattr(stcli, "main", fake_streamlit_main)
    monkeypatch.setattr(sys, "argv", ["pytest"])

    assert cli_main(["ui"]) == 0
    assert captured["argv"] == ["streamlit", "run", str(APP_PATH)]
