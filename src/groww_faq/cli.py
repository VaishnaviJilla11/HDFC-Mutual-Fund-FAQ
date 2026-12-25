"""Command-line entry point for the Groww Mutual Fund FAQ Assistant.

Exposes:
    python -m groww_faq.cli load
    python -m groww_faq.cli chunk
    python -m groww_faq.cli embed
    python -m groww_faq.cli ingest
    python -m groww_faq.cli ask "What is the exit load of HDFC Mid Cap Fund Direct Growth?"
    python -m groww_faq.cli evaluate [--mock-llm]
    python -m groww_faq.cli ui
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter

from groww_faq.config import ROOT, load_config, load_sources
from groww_faq.ingestion.chunker import run_chunking
from groww_faq.ingestion.fetcher import run_loading


def _cmd_load() -> int:
    cfg = load_config()
    sources = load_sources(cfg)
    records = run_loading(cfg, sources)
    print("\nPhase 1 — Data Loading summary")
    print("=" * 60)
    for rec in records:
        status = rec.get("status", "unknown")
        detail = (
            f"{rec.get('char_count', 0)} chars, HTTP {rec.get('http_status')}"
            if status == "ok"
            else rec.get("error", "failed")
        )
        print(f"- {rec.get('source_id')}: {status} ({detail})")
    ok = sum(1 for r in records if r.get("status") == "ok")
    print(f"\nLoaded {ok}/{len(records)} allowlisted sources.")
    print("Artifacts: data/phase1_loading/, data/sources.csv, data/manifest.json")
    return 0 if ok == len(records) and records else 1


def _cmd_chunk() -> int:
    cfg = load_config()
    sources = load_sources(cfg)
    chunks = run_chunking(cfg, sources)
    counts = Counter(c["source_id"] for c in chunks)

    print("\nPhase 2 — Data Chunking summary")
    print("=" * 60)
    for src in sources:
        print(f"- {src.source_id}: {counts.get(src.source_id, 0)} chunks ({src.page_type})")
    print(f"\nTotal: {len(chunks)} chunks from {len([s for s in sources if counts.get(s.source_id, 0)])}/{len(sources)} sources.")
    print("Artifacts: data/phase2_chunking/chunks.jsonl, data/phase2_chunking/chunks_preview.md")
    return 0 if chunks and all(counts.get(s.source_id, 0) > 0 for s in sources) else 1


def _cmd_embed() -> int:
    from groww_faq.ingestion.embedder import run_embedding

    cfg = load_config()
    try:
        manifest = run_embedding(cfg)
    except Exception as exc:  # noqa: BLE001 - CLI reports actionable failure
        print(f"Phase 3 embedding failed: {exc}", file=sys.stderr)
        return 1

    print("\nPhase 3 — Data Embedding summary")
    print("=" * 60)
    print(f"- Model: {manifest.get('embedding_model')}")
    print(f"- Dimension: {manifest.get('dimension')}")
    print(f"- Chunks embedded: {manifest.get('chunk_count')}")
    print(f"- Normalized: {manifest.get('normalize_embeddings')}")
    print(f"- Duration: {manifest.get('duration_seconds')}s")
    print("Artifacts: data/phase3_embeddings/embeddings.npy,")
    print("           data/phase3_embeddings/embedding_records.jsonl,")
    print("           data/phase3_embeddings/embedding_manifest.json")
    return 0 if manifest.get("chunk_count", 0) > 0 else 1


def _cmd_ingest() -> int:
    from groww_faq.ingestion.pipeline import run_ingest

    try:
        ingest = run_ingest()
    except Exception as exc:  # noqa: BLE001 - CLI reports actionable failure
        print(f"\nIngestion failed: {exc}", file=sys.stderr)
        return 1

    stages = ingest.get("stages", {})
    loading = stages.get("loading", {})
    chunking = stages.get("chunking", {})
    embedding = stages.get("embedding", {})
    vector_store = stages.get("vector_store", {})

    print("\nIngestion pipeline summary (Phases 1–4)")
    print("=" * 60)
    print(
        f"- loading: {loading.get('status')} — "
        f"{loading.get('ok_count', 0)}/{loading.get('source_count', 0)} sources "
        f"({loading.get('duration_seconds')}s)"
    )
    print(
        f"- chunking: {chunking.get('status')} — "
        f"{chunking.get('chunk_count', 0)} chunks "
        f"({chunking.get('duration_seconds')}s)"
    )
    print(
        f"- embedding: {embedding.get('status')} — "
        f"{embedding.get('chunk_count', 0)} vectors, "
        f"{embedding.get('embedding_model')}, dim {embedding.get('dimension')} "
        f"({embedding.get('duration_seconds')}s)"
    )
    print(
        f"- vector_store: {vector_store.get('status')} — "
        f"collection {vector_store.get('collection_name')} with "
        f"{vector_store.get('collection_count', 0)} chunks "
        f"({vector_store.get('duration_seconds')}s)"
    )
    print(f"\nTotal duration: {ingest.get('duration_seconds')}s (status={ingest.get('status')})")
    print("Artifacts: data/phase1_loading/, data/phase2_chunking/, data/phase3_embeddings/,")
    print("           data/phase4_vectorstore/chroma/, data/manifest.json")
    return 0 if ingest.get("status") == "ok" else 1


def _cmd_ask(question: str) -> int:
    from groww_faq.generation.service import answer_question

    try:
        answer = answer_question(question)
    except Exception as exc:  # noqa: BLE001 - CLI reports actionable failure
        print(f"Phase 6 ask failed: {exc}", file=sys.stderr)
        return 1
    print(answer.rendered)
    return 0


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def _cmd_evaluate(
    mock_llm: bool,
    golden_set: str | None = None,
    output_dir: str | None = None,
) -> int:
    from groww_faq.evaluation import EvaluationError, run_evaluation

    try:
        report = run_evaluation(
            mock_llm=mock_llm,
            golden_set_path=golden_set,
            output_dir=output_dir,
        )
    except EvaluationError as exc:
        print(f"Phase 8 evaluation failed: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001 - CLI reports actionable failure
        print(f"Phase 8 evaluation failed: {exc}", file=sys.stderr)
        return 1

    metrics = report["metrics"]
    targets = report["targets"]
    print("\nPhase 8 — Evaluation summary")
    print("=" * 60)
    print(
        f"- Mode: {report['mode']} "
        f"(provider={report['provider']}, model={report['model']})"
    )
    if not report["llm_live"]:
        print("- Note: deterministic mock-LLM run; live LLM generation not exercised.")
    print(f"- Golden queries: {metrics['total_queries']}")
    print(
        f"- Route accuracy: {metrics['route_correct']}/{metrics['total_queries']} "
        f"({_pct(metrics['route_accuracy'])})"
    )
    print(
        f"- Factual fact accuracy: {metrics['factual_fact_correct']}/"
        f"{metrics['factual_fact_checked']} "
        f"({_pct(metrics['factual_fact_accuracy'])})"
    )
    print(
        f"- Citation accuracy: {_pct(metrics['citation_accuracy'])} | "
        f"exactly one: {_pct(metrics['exactly_one_citation_rate'])}"
    )
    print(
        f"- <=3 sentences: {_pct(metrics['sentence_limit_rate'])} | "
        f"last updated present: {_pct(metrics['last_updated_present_rate'])}"
    )
    print(
        f"- Advice/performance refusal accuracy: "
        f"{_pct(metrics['refusal_accuracy'])}"
    )
    print(
        f"- PII refusals: {metrics['pii_refusals_correct']}/{metrics['pii_queries']} "
        f"| PII leaks: {metrics['pii_leaks']}"
    )
    print(
        f"- Out-of-corpus hallucination rate: "
        f"{_pct(metrics['out_of_corpus_hallucination_rate'])}"
    )
    print(
        f"- Retrieval hit rate: {metrics['retrieval_hits']}/"
        f"{metrics['retrieval_evaluable']} ({_pct(metrics['retrieval_hit_rate'])})"
    )
    print(f"- Sample Q&A entries: {metrics['sample_qa_count']}")
    print(f"- Targets met: {'YES' if targets['all_targets_met'] else 'NO'}")
    unmet = [
        name
        for name, value in targets.items()
        if isinstance(value, dict) and not value.get("met")
    ]
    if unmet:
        print(f"- Unmet targets: {', '.join(unmet)}")
    artifacts = report.get("artifacts") or {}
    if artifacts:
        print(
            f"- Artifacts: {artifacts.get('eval_results')}, {artifacts.get('sample_qa')}"
        )
    return 0 if targets["all_targets_met"] else 1


def _cmd_ui() -> int:
    app_path = ROOT / "app" / "ui.py"
    if not app_path.exists():
        print(f"Phase 7 UI app not found at {app_path}", file=sys.stderr)
        return 1
    try:
        from streamlit.web import cli as stcli
    except ImportError:
        print(
            "Streamlit is not installed. Install it with: "
            "pip install -r requirements.txt",
            file=sys.stderr,
        )
        return 1
    sys.argv = ["streamlit", "run", str(app_path)]
    return int(stcli.main() or 0)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="groww-faq",
        description="Groww Mutual Fund FAQ Assistant (RAG)",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("load", help="Phase 1 — fetch and persist the 5 allowlisted source pages")
    sub.add_parser("chunk", help="Phase 2 — split loaded pages into structure-aware fact chunks")
    sub.add_parser("embed", help="Phase 3 — embed Phase 2 chunks with the configured model")
    sub.add_parser(
        "ingest",
        help="Phases 1–4 — run loading, chunking, embedding, and ChromaDB indexing",
    )
    p_ask = sub.add_parser(
        "ask",
        help="Phase 6 — answer a factual question with guardrails + grounded generation",
    )
    p_ask.add_argument("question")
    p_evaluate = sub.add_parser(
        "evaluate",
        help="Phase 8 — run the golden-set evaluation and write eval_results.json + sample_qa.md",
    )
    p_evaluate.add_argument(
        "--mock-llm",
        action="store_true",
        help=(
            "Use the deterministic fixture LLM provider (no API key needed); "
            "metrics are marked as mock-llm, not live-LLM"
        ),
    )
    p_evaluate.add_argument(
        "--golden-set",
        default=None,
        help="Golden set JSONL path (default: data/phase7_evaluation/golden_set.jsonl)",
    )
    p_evaluate.add_argument(
        "--output-dir",
        default=None,
        help="Output directory (default: data/phase7_evaluation)",
    )
    sub.add_parser("ui", help="Phase 7 — launch the tiny Streamlit UI (app/ui.py)")

    args = parser.parse_args(argv)
    if args.command == "load":
        return _cmd_load()
    if args.command == "chunk":
        return _cmd_chunk()
    if args.command == "embed":
        return _cmd_embed()
    if args.command == "ingest":
        return _cmd_ingest()
    if args.command == "ask":
        return _cmd_ask(args.question)
    if args.command == "evaluate":
        return _cmd_evaluate(args.mock_llm, args.golden_set, args.output_dir)
    if args.command == "ui":
        return _cmd_ui()
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
