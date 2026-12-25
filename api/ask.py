"""Standalone Vercel function wrapper using the shared safe answer path."""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from groww_faq.serverless import api_payload

app = FastAPI(title="Groww Mutual Fund FAQ Assistant API")


@app.post("/")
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
