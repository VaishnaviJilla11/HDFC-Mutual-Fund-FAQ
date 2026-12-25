"""Phase 7 — Tiny Streamlit UI for the Groww Mutual Fund FAQ Assistant.

Run locally:
    streamlit run app/ui.py
or:
    python -m groww_faq.cli ui

The UI is intentionally minimal: welcome line, three example factual
questions, a single question input, the latest answer/refusal rendered from the
Phase 6 service, and the persistent disclaimer "Facts-only. No investment
advice.". It stores only the latest safe question/answer in Streamlit's
in-memory session state and never adds fields for personal identifiers.
"""

from __future__ import annotations

import base64
from pathlib import Path

import streamlit as st

from groww_faq.generation.service import answer_question
from groww_faq.guardrails.refusals import DISCLAIMER

WELCOME = "Hi! Ask me factual questions about HDFC Mutual Fund schemes."
TITLE = "Mutual Fund FAQ Assistant"
LOGO_PATH = Path(__file__).parent / "assets" / "groww_logo.webp"
EXAMPLES = [
    "What is the expense ratio of HDFC Large Cap Fund Direct Growth?",
    "What is the lock-in period for HDFC ELSS Tax Saver Fund Direct Plan Growth?",
    "What is the minimum SIP for HDFC Mid Cap Fund Direct Growth?",
]
CHAT_PLACEHOLDER = "Ask a factual question about the listed HDFC schemes..."
PII_WITHHELD_MESSAGE = (
    "This message was withheld because it contained personal identifiers."
)


def _init_state() -> None:
    """Initialize in-memory-only UI state (never persisted to disk)."""
    defaults = {
        "pending_question": "",
        "last_question": "",
        "last_answer": None,
        "last_error": "",
        "chat_pairs": [],
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _display_question(question: str, answer: object) -> str:
    """Never echo or retain a raw PII-bearing message."""
    if getattr(answer, "route", "") == "pii_refusal":
        return PII_WITHHELD_MESSAGE
    return question


def _answer(question: str):
    """Call the Phase 6 service, converting setup/provider errors to UI text."""
    try:
        return answer_question(question), ""
    except Exception as exc:  # noqa: BLE001 - UI shows an actionable error
        return None, str(exc)


def main() -> None:
    st.set_page_config(page_title=f"Groww {TITLE}", page_icon=str(LOGO_PATH), layout="wide")
    _init_state()

    st.markdown(
        """
        <style>
        :root {
            --groww-green: #00b386;
            --groww-green-dark: #078b70;
            --groww-ink: #1b2b28;
            --groww-muted: #63756f;
            --groww-line: #dfe8e5;
            --groww-surface: #f6faf8;
        }
        [data-testid="stAppViewContainer"] {
            background: linear-gradient(180deg, #f8fbf9 0%, #ffffff 58%);
            color: var(--groww-ink);
        }
        [data-testid="stHeader"] { background: #ffffff; border-bottom: 1px solid var(--groww-line); }
        [data-testid="stToolbar"] { right: 1rem; }
        [data-testid="stMainBlockContainer"] {
            max-width: 900px;
            padding-top: 2rem;
            padding-bottom: 7.5rem;
        }
        h1 {
            color: var(--groww-ink);
            font-size: 2rem;
            letter-spacing: 0;
            margin-bottom: 0.35rem;
        }
        [data-testid="stButton"] button {
            min-height: 72px;
            border: 1px solid var(--groww-line);
            border-radius: 8px;
            background: #ffffff;
            color: var(--groww-ink);
            text-align: left;
            box-shadow: 0 2px 8px rgba(27, 43, 40, 0.04);
            white-space: normal;
            line-height: 1.25;
        }
        [data-testid="stButton"] button:hover {
            border-color: var(--groww-green);
            color: var(--groww-green-dark);
            background: var(--groww-surface);
        }
        [data-testid="stChatInput"] {
            border: 1px solid var(--groww-line);
            border-radius: 24px;
            background: #ffffff;
            box-shadow: 0 8px 28px rgba(27, 43, 40, 0.10);
        }
        [data-testid="stChatInput"]:focus-within {
            border-color: var(--groww-green);
            box-shadow: 0 0 0 2px rgba(0, 179, 134, 0.10);
        }
        [data-testid="stChatMessage"] {
            border: none;
            border-radius: 12px;
            background: transparent;
            padding-top: 0.35rem;
            padding-bottom: 0.35rem;
        }
        [data-testid="stChatMessageAvatarUser"] {
            background: #eef7f3;
            color: var(--groww-green-dark);
        }
        [data-testid="stChatMessageAvatarAssistant"] {
            background: var(--groww-green);
        }
        [data-testid="stChatMessage"] [data-testid="stChatMessageContent"] {
            color: var(--groww-ink);
        }
        [data-testid="stCaptionContainer"] { color: var(--groww-muted); }
        hr { border-color: var(--groww-line); }
        .groww-brand-header {
            display: flex;
            align-items: center;
            gap: 16px;
            min-height: 64px;
            margin: 0 0 12px 0;
        }
        .groww-brand-header img {
            width: 108px;
            height: auto;
            flex: 0 0 108px;
        }
        .groww-brand-title {
            color: var(--groww-ink);
            font-size: 1.28rem;
            font-weight: 700;
            line-height: 1.2;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    logo_bytes = LOGO_PATH.read_bytes()
    logo_uri = "data:image/webp;base64," + base64.b64encode(logo_bytes).decode("ascii")
    st.markdown(
        f'<div class="groww-brand-header">'
        f'<img src="{logo_uri}" alt="Groww">'
        f'<div class="groww-brand-title">{TITLE}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    st.caption(WELCOME)

    cols = st.columns(3)
    for index, (col, example) in enumerate(zip(cols, EXAMPLES)):
        if col.button(example, key=f"example_question_{index}", use_container_width=True):
            st.session_state.pending_question = example

    typed_question = st.chat_input(CHAT_PLACEHOLDER)

    question = ""
    if isinstance(typed_question, str) and typed_question.strip():
        question = typed_question.strip()
        st.session_state.pending_question = ""
    elif st.session_state.get("pending_question"):
        question = str(st.session_state.pending_question)
        st.session_state.pending_question = ""

    if question:
        with st.spinner("Looking up approved sources..."):
            answer, error = _answer(question)
        if answer is not None:
            safe_question = _display_question(question, answer)
            st.session_state.last_question = safe_question
            st.session_state.last_answer = answer
            st.session_state.last_error = ""
            st.session_state.chat_pairs.append(
                {"question": safe_question, "answer": answer.rendered}
            )
        else:
            # Do not retain the raw question when the service fails.
            st.session_state.last_question = ""
            st.session_state.last_answer = None
            st.session_state.last_error = error

    last_error = st.session_state.get("last_error") or ""
    last_answer = st.session_state.get("last_answer")
    last_question = st.session_state.get("last_question") or ""

    if last_error:
        st.error(f"Unable to answer right now: {last_error}")
        st.info(
            "If the knowledge base has not been built yet, run: "
            "`python -m groww_faq.cli ingest`"
        )
    elif last_answer is not None:
        chat_pairs = st.session_state.get("chat_pairs") or []
        for pair in chat_pairs:
            with st.chat_message("user"):
                st.write(pair["question"])
            with st.chat_message("assistant", avatar="G"):
                st.markdown(pair["answer"])

    st.divider()
    st.caption(DISCLAIMER)


if __name__ == "__main__":
    main()
