from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse

ROOT = Path(__file__).resolve().parents[1]
CHUNKS_PATH = ROOT / "data" / "phase2_chunking" / "chunks.jsonl"

with CHUNKS_PATH.open("r", encoding="utf-8") as file:
    CHUNKS = [json.loads(line) for line in file if line.strip()]

SCHEMES = {
    "large": ("hdfc-large-cap-direct-growth", "HDFC Large Cap Fund Direct Growth"),
    "flexi": ("hdfc-flexi-cap-direct-growth", "HDFC Flexi Cap Direct Plan Growth"),
    "elss": ("hdfc-elss-tax-saver-direct-growth", "HDFC ELSS Tax Saver Fund Direct Plan Growth"),
    "mid": ("hdfc-mid-cap-direct-growth", "HDFC Mid Cap Fund Direct Growth"),
}

FACT_LABELS = (
    ("expense_ratio", r"expense\s+ratios?"),
    ("exit_load", r"exit\s+loads?"),
    ("minimum_sip", r"minimum\s+sip|\bsip\b"),
    ("lock_in", r"lock.?in"),
    ("riskometer", r"riskometers?|risk\s+level"),
    ("benchmark", r"benchmarks?"),
    ("fund_manager", r"fund\s+manager|manager\s+(?:name|of)|who\s+manages"),
)

app = FastAPI(title="Groww HDFC Mutual Fund FAQ Assistant")


def detect_scheme(query: str) -> str | None:
    lowered = query.lower()
    matches = []
    for source_id, name in SCHEMES.values():
        terms = [name.lower(), source_id.replace("-direct-growth", "")]
        if any(term in lowered for term in terms):
            matches.append(name)
    return matches[0] if len(matches) == 1 else None


def detect_fact(query: str) -> str | None:
    lowered = query.lower()
    for label, pattern in FACT_LABELS:
        if re.search(pattern, lowered):
            return label
    return None


def detect_pii(query: str) -> bool:
    return bool(
        re.search(r"\bpan\b|aadhaar|otp|email|phone|account(?:\s+number)?", query, re.I)
        or re.search(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b", query)
        or re.search(r"\b[6-9]\d{9}\b", query)
    )


def retrieve(query: str) -> list[dict[str, Any]]:
    scheme = detect_scheme(query)
    fact = detect_fact(query)
    candidates = list(CHUNKS)
    if scheme:
        candidates = [c for c in candidates if c["scheme_name"] == scheme]
    if fact:
        exact = [c for c in candidates if c.get("fact_label") == fact]
        if exact:
            candidates = exact
    return candidates[:4]


def groq_answer(question: str, chunks: list[dict[str, Any]]) -> dict[str, str]:
    api_key = os.getenv("GROQ_API_KEY")
    model = os.getenv("GROQ_MODEL_ID", "qwen/qwen3.8-27b")
    if not api_key:
        return {"route": "unavailable", "answer": "", "citation": ""}

    context = "\n\n".join(
        f"text: {chunk['text']}\nsource_url: {chunk['source_url']}\nfetched_at: {chunk['fetched_at']}"
        for chunk in chunks
    )
    prompt = (
        "Answer the question using only CONTEXT. Return JSON only with route, answer, "
        "citation_url, and last_updated. If context does not contain the answer, use "
        "route=not_found.\nQUESTION:\n"
        + question
        + "\n\nCONTEXT:\n"
        + context
    )

    try:
        from groq import Groq

        result = Groq(api_key=api_key).chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are a facts-only HDFC Mutual Fund FAQ assistant. Never provide advice."},
                {"role": "user", "content": prompt},
            ],
            temperature=0,
            max_tokens=220,
            response_format={"type": "json_object"},
        )
        parsed = json.loads(result.choices[0].message.content)
        return {
            "route": str(parsed.get("route", "not_found")),
            "answer": str(parsed.get("answer", "")),
            "citation": str(parsed.get("citation_url", "")),
            "last_updated": str(parsed.get("last_updated", "")),
        }
    except Exception:
        return {"route": "unavailable", "answer": "", "citation": ""}


PAGE = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Groww Mutual Fund FAQ Assistant</title>
  <style>
    :root { --green:#00d09c; --green-dark:#078b70; --ink:#1b2b28; --muted:#63756f; --line:#dfe8e5; }
    * { box-sizing:border-box; }
    body { margin:0; font-family:"Segoe UI",Arial,sans-serif; background:#fff; color:var(--ink); }
    header { height:72px; border-bottom:1px solid var(--line); display:flex; align-items:center; padding:0 32px; }
    .brand { display:flex; align-items:center; gap:12px; font-size:20px; font-weight:750; }
    .mark { width:38px;height:38px;border-radius:50%;background:linear-gradient(135deg,#5367ff 0 50%,#00d09c 51%);position:relative; }
    .mark:after { content:"";position:absolute;left:7px;right:7px;bottom:9px;height:8px;border-radius:8px;background:#fff;transform:rotate(-12deg); }
    main { min-height:calc(100vh - 72px); max-width:900px; margin:auto; display:flex; flex-direction:column; padding:24px 24px 16px; }
    .welcome { color:var(--muted); margin:0 0 18px; }
    .examples { display:grid; grid-template-columns:repeat(3,1fr); gap:12px; }
    .examples button { min-height:72px; border:1px solid var(--line); border-radius:8px; background:#fff; color:var(--ink); text-align:left; padding:14px; cursor:pointer; }
    .examples button:hover { border-color:var(--green); }
    #messages { flex:1; overflow:auto; padding:20px 0 8px; }
    .message { max-width:78%; margin:10px 0; padding:12px 14px; border-radius:12px; line-height:1.45; }
    .user { margin-left:auto; background:#eef7f3; }
    .assistant { border:1px solid var(--line); background:#fff; }
    .assistant a { color:var(--green-dark); }
    form { display:flex; gap:8px; border:1px solid var(--line); border-radius:24px; padding:7px 8px 7px 18px; box-shadow:0 8px 28px rgba(27,43,40,.08); }
    input { flex:1; border:0; outline:0; font-size:16px; color:var(--ink); }
    button.send { width:42px;height:42px;border:0;border-radius:50%;background:var(--green);color:#fff;font-size:20px;cursor:pointer; }
    .disclaimer { text-align:center; color:#8a9a95; font-size:13px; margin:12px 0 0; }
    @media(max-width:700px){ header{padding:0 16px}.examples{grid-template-columns:1fr}.examples button{min-height:56px}.message{max-width:92%}main{padding:16px 12px 12px} }
  </style>
</head>
<body>
  <header><div class="brand"><div class="mark"></div><div>Groww <span style="margin-left:8px;font-weight:700">Mutual Fund FAQ Assistant</span></div></div></header>
  <main>
    <p class="welcome">Hi! Ask me factual questions about HDFC Mutual Fund schemes.</p>
    <div class="examples">
      <button onclick="ask(this.dataset.q)" data-q="What is the expense ratio of HDFC Large Cap Fund Direct Growth?">What is the expense ratio of HDFC Large Cap Fund Direct Growth?</button>
      <button onclick="ask(this.dataset.q)" data-q="What is the lock-in period for HDFC ELSS Tax Saver Fund Direct Plan Growth?">What is the lock-in period for HDFC ELSS Tax Saver Fund Direct Plan Growth?</button>
      <button onclick="ask(this.dataset.q)" data-q="What is the minimum SIP for HDFC Mid Cap Fund Direct Growth?">What is the minimum SIP for HDFC Mid Cap Fund Direct Growth?</button>
    </div>
    <div id="messages"></div>
    <form onsubmit="event.preventDefault();ask(document.querySelector('input').value)">
      <input aria-label="Question" placeholder="Ask a factual question about the listed HDFC schemes...">
      <button class="send" type="submit">↑</button>
    </form>
    <p class="disclaimer">Facts-only. No investment advice.</p>
  </main>
  <script>
    async function ask(question){
      if(!question.trim()) return;
      const input=document.querySelector('input'); input.value='';
      const messages=document.getElementById('messages');
      messages.insertAdjacentHTML('beforeend',`<div class="message user"></div>`);
      messages.lastElementChild.textContent=question;
      const waiting=document.createElement('div'); waiting.className='message assistant'; waiting.textContent='Checking approved sources...'; messages.appendChild(waiting);
      const response=await fetch('/api/ask',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question})});
      const data=await response.json(); waiting.innerHTML=data.html;
      messages.scrollTop=messages.scrollHeight;
    }
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    return HTMLResponse(PAGE)


@app.get("/api", response_class=JSONResponse)
async def api_status() -> JSONResponse:
    return JSONResponse({"status": "ok", "app": "Groww HDFC Mutual Fund FAQ Assistant"})


@app.post("/api/ask")
async def ask(request: Request) -> JSONResponse:
    body = await request.json()
    question = str(body.get("question", "")).strip()
    if not question:
        return JSONResponse({"html": "Please enter a factual question."})

    if detect_pii(question):
        text = "Please don't share PAN, Aadhaar, account numbers, OTPs, emails, or phone — I can't accept or store them. I can answer factual questions about the listed HDFC Mutual Fund schemes using official Groww pages."
        return JSONResponse({"html": text})

    chunks = retrieve(question)
    lowered = question.lower()
    if any(word in lowered for word in ("joke", "weather", "capital of", "president", "prime minister", "football")):
        text = "I'm a facts-only assistant for the listed HDFC Mutual Fund schemes. Try asking about expense ratio, exit load, minimum SIP, lock-in, riskometer, or benchmark."
        return JSONResponse({"html": text + " Facts-only. No investment advice."})

    if any(word in lowered for word in ("buy", "sell", "should i invest", "portfolio", "best fund", "better fund", "recommend")):
        amc = "https://groww.in/mutual-funds/amc/hdfc-mutual-funds"
        text = f"I can only share facts from official Groww pages and can't give investment advice or recommendations. For general investor education, see: <a href='{amc}' target='_blank'>official page</a>. Facts-only. No investment advice."
        return JSONResponse({"html": text})

    groq = groq_answer(question, chunks)
    if groq["route"] == "answer" and groq["answer"]:
        citation = groq["citation"]
        date = groq["last_updated"]
        if not re.match(r"^https://groww\.in/", citation):
            citation = chunks[0]["source_url"] if chunks else "https://groww.in/mutual-funds/amc/hdfc-mutual-funds"
        date = date if re.match(r"^\d{4}-\d{2}-\d{2}$", date) else (chunks[0].get("fetched_at", "")[:10] if chunks else "")
        html = f"{groq['answer']} <a href='{citation}' target='_blank'>[Source]</a>"
        if date:
            html += f"<br><br>Last updated from sources: {date}"
        return JSONResponse({"html": html})

    if chunks:
        chunk = chunks[0]
        text = chunk["text"]
        citation = chunk["source_url"]
        date = chunk["fetched_at"][:10]
        html = f"{text} <a href='{citation}' target='_blank'>[Source]</a><br><br>Last updated from sources: {date}"
        if groq["route"] == "unavailable":
            return JSONResponse({"html": html})

    text = "I couldn't find that in the approved HDFC Mutual Fund pages I can use."
    citation = chunks[0]["source_url"] if chunks else "https://groww.in/mutual-funds/amc/hdfc-mutual-funds"
    return JSONResponse({"html": f"{text} You can check the official page here: <a href='{citation}' target='_blank'>official page</a>. Facts-only. No investment advice."})
