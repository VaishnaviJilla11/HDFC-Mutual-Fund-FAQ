from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse

from groww_faq.serverless import api_payload

app = FastAPI(title="Groww HDFC Mutual Fund FAQ Assistant")

PAGE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Groww Mutual Fund FAQ Assistant</title>
  <style>
    :root { --green:#00b386; --green-dark:#078b70; --ink:#1b2b28; --muted:#63756f; --line:#dfe8e5; }
    * { box-sizing:border-box; }
    body { margin:0; font-family:Arial,sans-serif; background:#fff; color:var(--ink); }
    header { height:72px; border-bottom:1px solid var(--line); display:flex; align-items:center; padding:0 32px; }
    .brand { font-size:20px; font-weight:700; }
    main { min-height:calc(100vh - 72px); max-width:900px; margin:auto; display:flex; flex-direction:column; padding:24px; }
    .welcome { color:var(--muted); margin:0 0 18px; }
    .examples { display:grid; grid-template-columns:repeat(3,1fr); gap:12px; }
    .examples button { min-height:72px; border:1px solid var(--line); border-radius:8px; background:#fff; color:var(--ink); text-align:left; padding:14px; cursor:pointer; }
    .examples button:hover { border-color:var(--green); }
    #messages { flex:1; overflow:auto; padding:20px 0 8px; }
    .message { max-width:78%; margin:10px 0; padding:12px 14px; border-radius:12px; line-height:1.45; white-space:pre-wrap; }
    .user { margin-left:auto; background:#eef7f3; }
    .assistant { border:1px solid var(--line); background:#fff; }
    .assistant a { color:var(--green-dark); }
    form { display:flex; gap:8px; border:1px solid var(--line); border-radius:24px; padding:7px 8px 7px 18px; }
    input { flex:1; border:0; outline:0; font-size:16px; color:var(--ink); }
    button.send { width:42px;height:42px;border:0;border-radius:50%;background:var(--green);color:#fff;font-size:20px;cursor:pointer; }
    .disclaimer { text-align:center; color:#63756f; font-size:13px; margin:12px 0 0; }
    @media(max-width:700px){ header{padding:0 16px}.examples{grid-template-columns:1fr}.examples button{min-height:56px}.message{max-width:92%}main{padding:16px 12px 12px} }
  </style>
</head>
<body>
  <header><div class="brand">Groww · Mutual Fund FAQ Assistant</div></header>
  <main>
    <p class="welcome">Hi! Ask me factual questions about HDFC Mutual Fund schemes.</p>
    <div class="examples">
      <button type="button" data-q="What is the expense ratio of HDFC Large Cap Fund Direct Growth?">What is the expense ratio of HDFC Large Cap Fund Direct Growth?</button>
      <button type="button" data-q="What is the lock-in period for HDFC ELSS Tax Saver Fund Direct Plan Growth?">What is the lock-in period for HDFC ELSS Tax Saver Fund Direct Plan Growth?</button>
      <button type="button" data-q="What is the minimum SIP for HDFC Mid Cap Fund Direct Growth?">What is the minimum SIP for HDFC Mid Cap Fund Direct Growth?</button>
    </div>
    <div id="messages" aria-live="polite"></div>
    <form id="ask-form">
      <input aria-label="Question" placeholder="Ask a factual question about the listed HDFC schemes...">
      <button class="send" type="submit" aria-label="Send question">↑</button>
    </form>
    <p class="disclaimer">Facts-only. No investment advice.</p>
  </main>
  <script>
    const messages = document.getElementById('messages');
    const input = document.querySelector('input');
    async function ask(question) {
      if (!question.trim()) return;
      input.value = '';
      const user = document.createElement('div');
      user.className = 'message user';
      user.textContent = question;
      messages.appendChild(user);
      const reply = document.createElement('div');
      reply.className = 'message assistant';
      reply.textContent = 'Checking approved sources...';
      messages.appendChild(reply);
      try {
        const response = await fetch('/api/ask', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({question})
        });
        if (!response.ok) throw new Error('Request failed');
        const data = await response.json();
        reply.replaceChildren();
        const text = document.createElement('span');
        text.textContent = data.answer || 'Unable to answer right now.';
        reply.appendChild(text);
        if (data.citation_url) {
          const link = document.createElement('a');
          link.href = data.citation_url;
          link.target = '_blank';
          link.rel = 'noopener noreferrer';
          link.textContent = ' [Source]';
          reply.appendChild(link);
        }
        if (data.last_updated) {
          const date = document.createElement('div');
          date.textContent = `Last updated from sources: ${data.last_updated}`;
          date.style.marginTop = '12px';
          reply.appendChild(date);
        }
      } catch (_) {
        reply.textContent = 'Unable to answer right now. Please try again later.';
      }
      messages.scrollTop = messages.scrollHeight;
    }
    document.getElementById('ask-form').addEventListener('submit', event => {
      event.preventDefault();
      ask(input.value);
    });
    document.querySelectorAll('.examples button').forEach(button => {
      button.addEventListener('click', () => ask(button.dataset.q || ''));
    });
  </script>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    return HTMLResponse(PAGE)


@app.get("/api", response_class=JSONResponse)
async def api_status() -> JSONResponse:
    return JSONResponse({"status": "ok", "app": "Groww HDFC Mutual Fund FAQ Assistant"})


@app.post("/api/ask")
async def ask(request: Request) -> JSONResponse:
    try:
        body = await request.json()
    except ValueError:
        return JSONResponse({"error": "Request body must be valid JSON."}, status_code=400)
    if not isinstance(body, dict):
        return JSONResponse({"error": "Request body must be a JSON object."}, status_code=400)
    question = str(body.get("question", "")).strip()
    if not question:
        return JSONResponse({"error": "Please enter a factual question."}, status_code=400)
    return JSONResponse(api_payload(question))
