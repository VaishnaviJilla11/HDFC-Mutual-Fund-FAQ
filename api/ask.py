from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

ROOT = Path(__file__).resolve().parents[1]
CHUNKS_PATH = ROOT / "data" / "phase2_chunking" / "chunks.jsonl"
CHUNKS: list[dict[str, Any]] = []
if CHUNKS_PATH.exists():
    CHUNKS = [json.loads(line) for line in CHUNKS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]

app = FastAPI()


def scheme_name(query: str) -> str | None:
    names = [
        "HDFC Large Cap Fund Direct Growth",
        "HDFC Flexi Cap Direct Plan Growth",
        "HDFC ELSS Tax Saver Fund Direct Plan Growth",
        "HDFC Mid Cap Fund Direct Growth",
    ]
    lowered = query.lower()
    matches = [name for name in names if name.lower() in lowered]
    if not matches:
        aliases = {"large cap": names[0], "flexi cap": names[1], "elss": names[2], "mid cap": names[3]}
        matches = [name for alias, name in aliases.items() if alias in lowered]
    return matches[0] if len(matches) == 1 else None


def fact_label(query: str) -> str | None:
    lowered = query.lower()
    patterns = (
        ("expense_ratio", r"expense\s+ratios?"),
        ("exit_load", r"exit\s+loads?"),
        ("minimum_sip", r"minimum\s+sip|\bsip\b"),
        ("lock_in", r"lock.?in"),
        ("riskometer", r"riskometers?|risk\s+level"),
        ("benchmark", r"benchmarks?"),
        ("fund_manager", r"fund\s+manager|manager\s+(?:name|of)|who\s+manages"),
    )
    for label, pattern in patterns:
        if re.search(pattern, lowered):
            return label
    return None


def retrieve(query: str) -> list[dict[str, Any]]:
    candidates = list(CHUNKS)
    scheme = scheme_name(query)
    if scheme:
        candidates = [chunk for chunk in candidates if chunk.get("scheme_name") == scheme]
    label = fact_label(query)
    if label:
        exact = [chunk for chunk in candidates if chunk.get("fact_label") == label]
        if exact:
            candidates = exact
    return candidates[:4]


def pii(query: str) -> bool:
    return bool(
        re.search(r"\bpan\b|aadhaar|otp|email|phone|account(?:\s+number)?", query, re.I)
        or re.search(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b", query)
        or re.search(r"\b[6-9]\d{9}\b", query)
    )


def render_answer(query: str, chunks: list[dict[str, Any]]) -> str:
    if pii(query):
        return "Please don't share PAN, Aadhaar, account numbers, OTPs, emails, or phone — I can't accept or store them. I can answer factual questions about the listed HDFC Mutual Fund schemes using official Groww pages."

    lowered = query.lower()
    if any(word in lowered for word in ("joke", "weather", "capital of", "president", "prime minister", "football")):
        return "I'm a facts-only assistant for the listed HDFC Mutual Fund schemes. Try asking about expense ratio, exit load, minimum SIP, lock-in, riskometer, or benchmark. Facts-only. No investment advice."
    if any(word in lowered for word in ("buy", "sell", "should i invest", "portfolio", "best fund", "better fund", "recommend")):
        return "I can only share facts from official Groww pages and can't give investment advice or recommendations. For general investor education, see: <a href='https://groww.in/mutual-funds/amc/hdfc-mutual-funds' target='_blank'>official page</a>. Facts-only. No investment advice."

    if not chunks:
        return "I couldn't find that in the approved HDFC Mutual Fund pages I can use. You can check the official page here: <a href='https://groww.in/mutual-funds/amc/hdfc-mutual-funds' target='_blank'>official page</a>. Facts-only. No investment advice."

    chunk = chunks[0]
    api_key = os.getenv("GROQ_API_KEY")
    model = os.getenv("GROQ_MODEL_ID", "qwen/qwen3.8-27b")
    if api_key:
        try:
            from groq import Groq

            context = "\n\n".join(
                f"text: {item['text']}\nsource_url: {item['source_url']}\nfetched_at: {item['fetched_at']}"
                for item in chunks
            )
            result = Groq(api_key=api_key).chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": "Answer only from CONTEXT. Return JSON only with route, answer, citation_url, and last_updated. Never give advice."},
                    {"role": "user", "content": f"QUESTION:\n{query}\n\nCONTEXT:\n{context}"},
                ],
                temperature=0,
                max_tokens=220,
                response_format={"type": "json_object"},
            )
            parsed = json.loads(result.choices[0].message.content)
            if parsed.get("route") == "answer" and parsed.get("answer"):
                citation = parsed.get("citation_url") or chunk["source_url"]
                date = parsed.get("last_updated") or chunk["fetched_at"][:10]
                if not re.match(r"^https://groww\.in/", str(citation)):
                    citation = chunk["source_url"]
                return f"{parsed['answer']} <a href='{citation}' target='_blank'>[Source]</a><br><br>Last updated from sources: {date}"
        except Exception:
            pass

    citation = chunk["source_url"]
    date = chunk["fetched_at"][:10]
    return f"{chunk['text']} <a href='{citation}' target='_blank'>[Source]</a><br><br>Last updated from sources: {date}"


@app.post("/")
@app.post("/api/ask")
async def ask(request: Request) -> JSONResponse:
    body = await request.json()
    question = str(body.get("question", "")).strip()
    if not question:
        return JSONResponse({"html": "Please enter a factual question."})
    return JSONResponse({"html": render_answer(question, retrieve(question))})
