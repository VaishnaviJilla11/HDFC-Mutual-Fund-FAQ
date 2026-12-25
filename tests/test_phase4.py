"""Tests for Phase 4 — Vector DB (ChromaDB) and ingestion pipeline."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from groww_faq.config import ROOT, load_config, load_sources
from groww_faq.ingestion import pipeline as pipeline_mod
from groww_faq.ingestion import vector_store as vector_store_mod
from groww_faq.ingestion.vector_store import METADATA_FIELDS, run_vector_store


def _read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _make_cfg(base: Path) -> dict:
    cfg = copy.deepcopy(load_config())
    for key, rel in (
        ("data_dir", "data"),
        ("phase1_dir", "data/phase1_loading"),
        ("phase2_dir", "data/phase2_chunking"),
        ("phase3_dir", "data/phase3_embeddings"),
        ("phase4_dir", "data/phase4_vectorstore"),
    ):
        cfg["paths"][key] = str(base / rel)
    cfg["vector_store"]["persist_directory"] = str(base / "data/phase4_vectorstore/chroma")
    return cfg


def _chunk(
    chunk_id: str,
    source_id: str,
    scheme_name: str,
    fact_label: str,
    text: str,
    content_sha256: str,
) -> dict:
    return {
        "chunk_id": chunk_id,
        "source_id": source_id,
        "source_url": f"https://groww.in/mutual-funds/{source_id}",
        "page_type": "scheme",
        "scheme_name": scheme_name,
        "section": "Facts",
        "fact_label": fact_label,
        "text": text,
        "fetched_at": "2026-12-25T00:00:00Z",
        "content_sha256": content_sha256,
    }


def _sample_chunks() -> tuple[list[dict], np.ndarray]:
    chunks = [
        _chunk(
            "chunk-a1",
            "s1",
            "Demo Scheme A",
            "expense_ratio",
            "Demo Scheme A — Expense ratio: 1.00%.",
            "sha-a1",
        ),
        _chunk(
            "chunk-a2",
            "s1",
            "Demo Scheme A",
            "exit_load",
            "Demo Scheme A — Exit load: Nil.",
            "sha-a2",
        ),
        _chunk(
            "chunk-b1",
            "s2",
            "Demo Scheme B",
            "minimum_sip",
            "Demo Scheme B — Minimum SIP: ₹500.",
            "sha-b1",
        ),
    ]
    vectors = np.array(
        [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
        dtype=np.float32,
    )
    return chunks, vectors


def _write_phase_inputs(
    base: Path,
    cfg: dict,
    chunks: list[dict],
    vectors: np.ndarray,
    *,
    manifest_model: str | None = None,
) -> dict:
    phase2_dir = Path(cfg["paths"]["phase2_dir"])
    phase3_dir = Path(cfg["paths"]["phase3_dir"])
    phase2_dir.mkdir(parents=True, exist_ok=True)
    phase3_dir.mkdir(parents=True, exist_ok=True)

    chunks_path = phase2_dir / "chunks.jsonl"
    chunks_path.write_text(
        "\n".join(json.dumps(c, ensure_ascii=False) for c in chunks) + "\n",
        encoding="utf-8",
    )

    array = np.asarray(vectors, dtype=np.float32)
    np.save(phase3_dir / "embeddings.npy", array)

    model = manifest_model or cfg["embedding"]["model_name"]
    records = [
        {
            "row_index": idx,
            "chunk_id": chunk["chunk_id"],
            "source_url": chunk["source_url"],
            "embedding_model": model,
        }
        for idx, chunk in enumerate(chunks)
    ]
    (phase3_dir / "embedding_records.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
        encoding="utf-8",
    )

    manifest = {
        "status": "ok",
        "embedding_model": model,
        "dimension": int(array.shape[1]),
        "chunk_count": len(chunks),
        "chunks_content_hash": hashlib.sha256(chunks_path.read_bytes()).hexdigest(),
    }
    (phase3_dir / "embedding_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest


def _open_collection(persist_dir: str | Path, collection_name: str):
    import chromadb
    from chromadb.config import Settings

    client = chromadb.PersistentClient(
        path=str(persist_dir), settings=Settings(anonymized_telemetry=False)
    )
    return client.get_collection(collection_name)


def _write_shared_manifest(base: Path, data: dict) -> None:
    data_dir = base / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "manifest.json").write_text(
        json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def _read_shared_manifest(base: Path) -> dict:
    return json.loads((base / "data/manifest.json").read_text(encoding="utf-8"))


def test_phase4_saved_chroma_collection_matches_chunks():
    cfg = load_config()
    chunks = _read_jsonl(ROOT / "data/phase2_chunking/chunks.jsonl")
    embeddings = np.load(ROOT / "data/phase3_embeddings/embeddings.npy")
    persist_dir = ROOT / cfg["vector_store"]["persist_directory"]

    assert persist_dir.is_dir()
    assert len(chunks) == 101

    collection = _open_collection(persist_dir, cfg["vector_store"]["collection_name"])
    assert collection.count() == len(chunks)
    assert vector_store_mod._collection_space(collection) == (
        cfg["vector_store"]["distance"]
    ) == "cosine"

    stored = collection.get(include=["documents", "metadatas", "embeddings"])
    assert len(stored["ids"]) == len(chunks)
    assert set(stored["ids"]) == {c["chunk_id"] for c in chunks}

    by_id = {
        chunk_id: (doc, meta)
        for chunk_id, doc, meta in zip(
            stored["ids"], stored["documents"], stored["metadatas"]
        )
    }
    for chunk in chunks:
        doc, meta = by_id[chunk["chunk_id"]]
        assert doc == chunk["text"]
        assert set(meta) == set(METADATA_FIELDS)
        for field in METADATA_FIELDS:
            assert meta[field] == chunk[field]

    stored_embeddings = np.asarray(stored["embeddings"], dtype=np.float32)
    assert stored_embeddings.shape == embeddings.shape
    assert np.allclose(stored_embeddings, embeddings, atol=1e-5)

    # Cosine query using a stored ELSS lock-in vector returns that exact chunk.
    lock_idx = next(
        idx
        for idx, chunk in enumerate(chunks)
        if chunk["fact_label"] == "lock_in" and "ELSS" in chunk["scheme_name"]
    )
    lock_chunk = chunks[lock_idx]
    query = collection.query(
        query_embeddings=[embeddings[lock_idx].tolist()],
        n_results=3,
        where={"scheme_name": lock_chunk["scheme_name"]},
        include=["documents", "metadatas", "distances"],
    )
    assert query["ids"][0][0] == lock_chunk["chunk_id"]
    assert query["distances"][0][0] < 1e-4
    assert "lock-in" in query["documents"][0][0].lower()
    assert all(
        meta["scheme_name"] == lock_chunk["scheme_name"]
        for meta in query["metadatas"][0]
    )

    # Semantic query with the shared embedder also resolves the lock-in chunk.
    from groww_faq.ingestion.embedder import Embedder

    embedder = Embedder(cfg, ROOT)
    qv = embedder.encode(["What is the lock-in period of HDFC ELSS Tax Saver Fund?"])[0]
    semantic = collection.query(
        query_embeddings=[qv.tolist()],
        n_results=3,
        where={"scheme_name": lock_chunk["scheme_name"]},
        include=["documents", "metadatas", "distances"],
    )
    top_doc = semantic["documents"][0][0].lower()
    assert "lock-in" in top_doc
    assert 1.0 - semantic["distances"][0][0] >= cfg["retrieval"]["similarity_threshold"]

    shared = json.loads((ROOT / "data/manifest.json").read_text(encoding="utf-8"))
    assert shared["last_run"]["phase"] == "ingest"
    assert shared["last_run"]["status"] == "ok"
    for block in ("loading", "chunking", "embedding", "vector_store", "ingest"):
        assert shared[block]["status"] == "ok"

    vs_block = shared["vector_store"]
    assert vs_block["collection_name"] == cfg["vector_store"]["collection_name"]
    assert vs_block["collection_count"] == len(chunks)
    assert vs_block["chunk_count"] == len(chunks)
    assert vs_block["embedding_model"] == cfg["embedding"]["model_name"]
    assert vs_block["persist_directory"] == cfg["vector_store"]["persist_directory"]
    assert vs_block["distance"] == "cosine"
    assert vs_block["hnsw_space"] == "cosine"
    assert vs_block["duration_seconds"] >= 0

    ingest = shared["ingest"]
    assert ingest["counts"] == {
        "sources": 5,
        "chunks": len(chunks),
        "embeddings": len(chunks),
        "collection_count": len(chunks),
    }
    assert set(ingest["stages"]) == {"loading", "chunking", "embedding", "vector_store"}


def test_run_vector_store_is_idempotent_and_replaces_stale_chunks(tmp_path):
    cfg = _make_cfg(tmp_path)
    cfg["vector_store"]["upsert_batch_size"] = 2  # exercise batching (3 chunks -> 2 batches)
    chunks, vectors = _sample_chunks()
    _write_phase_inputs(tmp_path, cfg, chunks, vectors)
    _write_shared_manifest(
        tmp_path,
        {
            "last_run": {"phase": "embedding", "timestamp": "2026-12-25T00:00:00Z", "status": "ok"},
            "loading": {"status": "ok", "source_count": 5},
            "chunking": {"status": "ok", "chunk_count": len(chunks)},
            "embedding": {"status": "ok", "chunk_count": len(chunks)},
        },
    )

    block = run_vector_store(cfg, tmp_path)
    assert block["status"] == "ok"
    assert block["collection_name"] == cfg["vector_store"]["collection_name"]
    assert block["collection_count"] == 3
    assert block["chunk_count"] == 3
    assert block["embedding_model"] == cfg["embedding"]["model_name"]
    assert block["embedding_dimension"] == 4
    assert block["persist_directory"] == "data/phase4_vectorstore/chroma"
    assert block["distance"] == "cosine"
    assert block["hnsw_space"] == "cosine"
    assert block["upsert_batch_size"] == 2
    assert block["upsert_batches"] == 2
    assert block["stale_sources_removed"] == []
    assert block["sources"] == [
        {"source_id": "s1", "chunk_count": 2},
        {"source_id": "s2", "chunk_count": 1},
    ]
    assert block["duration_seconds"] >= 0

    shared = _read_shared_manifest(tmp_path)
    assert shared["vector_store"] == block
    assert shared["last_run"]["phase"] == "vector_store"
    assert shared["last_run"]["status"] == "ok"
    assert shared["loading"] == {"status": "ok", "source_count": 5}
    assert shared["chunking"] == {"status": "ok", "chunk_count": 3}
    assert shared["embedding"] == {"status": "ok", "chunk_count": 3}

    collection = _open_collection(
        cfg["vector_store"]["persist_directory"], cfg["vector_store"]["collection_name"]
    )
    assert collection.count() == 3
    assert vector_store_mod._collection_space(collection) == "cosine"

    query = collection.query(
        query_embeddings=[vectors[0].tolist()],
        n_results=1,
        where={"scheme_name": "Demo Scheme A"},
        include=["documents", "metadatas", "distances"],
    )
    assert query["ids"][0] == ["chunk-a1"]
    assert query["distances"][0][0] < 1e-5
    meta = query["metadatas"][0][0]
    assert set(meta) == set(METADATA_FIELDS)
    assert meta["source_url"] == chunks[0]["source_url"]
    assert meta["fact_label"] == "expense_ratio"
    assert meta["content_sha256"] == "sha-a1"

    # Idempotent re-run: same ids, no duplicates, manifest refreshed.
    block_again = run_vector_store(cfg, tmp_path)
    assert block_again["status"] == "ok"
    assert block_again["collection_count"] == 3
    collection = _open_collection(
        cfg["vector_store"]["persist_directory"], cfg["vector_store"]["collection_name"]
    )
    assert collection.count() == 3
    assert sorted(collection.get(include=[])["ids"]) == [
        "chunk-a1",
        "chunk-a2",
        "chunk-b1",
    ]

    # Page edit: chunk-a2 disappears from s1 and chunk-a1 content changes;
    # s1's stale chunks are replaced while s1's rows are upserted.
    updated_chunks = [
        _chunk(
            "chunk-a1",
            "s1",
            "Demo Scheme A",
            "expense_ratio",
            "Demo Scheme A — Expense ratio: 0.50%.",
            "sha-a1-v2",
        ),
        chunks[2],
    ]
    updated_vectors = vectors[[0, 2]]
    _write_phase_inputs(tmp_path, cfg, updated_chunks, updated_vectors)
    block_edit = run_vector_store(cfg, tmp_path)
    assert block_edit["status"] == "ok"
    assert block_edit["collection_count"] == 2
    assert block_edit["stale_sources_removed"] == []
    collection = _open_collection(
        cfg["vector_store"]["persist_directory"], cfg["vector_store"]["collection_name"]
    )
    assert collection.count() == 2
    stored = collection.get(include=["documents"])
    stored_docs = dict(zip(stored["ids"], stored["documents"]))
    assert set(stored_docs) == {"chunk-a1", "chunk-b1"}
    assert stored_docs["chunk-a1"] == "Demo Scheme A — Expense ratio: 0.50%."
    assert "chunk-a2" not in stored_docs

    # Removed source: s2 is no longer part of the current corpus, so its stale
    # chunks are pruned from the collection.
    _write_phase_inputs(tmp_path, cfg, updated_chunks[:1], updated_vectors[:1])
    block_prune = run_vector_store(cfg, tmp_path)
    assert block_prune["status"] == "ok"
    assert block_prune["collection_count"] == 1
    assert block_prune["stale_sources_removed"] == ["s2"]
    collection = _open_collection(
        cfg["vector_store"]["persist_directory"], cfg["vector_store"]["collection_name"]
    )
    assert collection.count() == 1
    assert collection.get(include=[])["ids"] == ["chunk-a1"]


def test_run_vector_store_validates_inputs_and_records_failure(tmp_path):
    chunks, vectors = _sample_chunks()
    model = load_config()["embedding"]["model_name"]

    # 1) Persisted embedding model differs from config.yaml.
    base = tmp_path / "model_mismatch"
    cfg = _make_cfg(base)
    _write_phase_inputs(base, cfg, chunks, vectors, manifest_model="other/model")
    _write_shared_manifest(base, {"loading": {"status": "ok"}})

    with pytest.raises(RuntimeError, match="Embedding model mismatch"):
        run_vector_store(cfg, base)

    shared = _read_shared_manifest(base)
    assert shared["loading"] == {"status": "ok"}
    assert shared["vector_store"]["status"] == "failed"
    assert "Embedding model mismatch" in shared["vector_store"]["error"]
    assert shared["vector_store"]["embedding_model"] == model
    assert shared["last_run"] == {
        "phase": "vector_store",
        "timestamp": shared["vector_store"]["timestamp"],
        "status": "failed",
    }
    assert not (base / "data/phase4_vectorstore/chroma").exists()

    # 2) Vector count differs from chunk count.
    base = tmp_path / "count_mismatch"
    cfg = _make_cfg(base)
    _write_phase_inputs(base, cfg, chunks, vectors)
    np.save(Path(cfg["paths"]["phase3_dir"]) / "embeddings.npy", vectors[:2])

    with pytest.raises(RuntimeError, match="Embedding count mismatch"):
        run_vector_store(cfg, base)

    shared = _read_shared_manifest(base)
    assert shared["vector_store"]["status"] == "failed"
    assert "Embedding count mismatch" in shared["vector_store"]["error"]
    assert shared["last_run"]["phase"] == "vector_store"
    assert shared["last_run"]["status"] == "failed"
    assert not (base / "data/phase4_vectorstore/chroma").exists()

    # 3) Missing/empty chunks fail fast and mark the manifest failed.
    base = tmp_path / "missing_chunks"
    cfg = _make_cfg(base)
    (base / "data").mkdir(parents=True)

    with pytest.raises(RuntimeError, match="No chunks found"):
        run_vector_store(cfg, base)

    shared = _read_shared_manifest(base)
    assert shared["vector_store"]["status"] == "failed"
    assert "No chunks found" in shared["vector_store"]["error"]
    assert shared["last_run"]["phase"] == "vector_store"
    assert shared["last_run"]["status"] == "failed"


def test_run_ingest_runs_stages_in_order_and_writes_manifest(tmp_path, monkeypatch):
    cfg = _make_cfg(tmp_path)
    sources = load_sources(cfg)
    expected_chunks = len(sources) * 2
    preexisting = {
        "loading": {"status": "ok", "source_count": len(sources)},
        "chunking": {"status": "ok", "chunk_count": expected_chunks},
        "embedding": {"status": "ok", "chunk_count": expected_chunks},
    }
    _write_shared_manifest(tmp_path, copy.deepcopy(preexisting))

    calls: list[str] = []

    def fake_loading(cfg_arg, sources_arg):
        calls.append("loading")
        return [{"source_id": s.source_id, "status": "ok"} for s in sources_arg]

    def fake_chunking(cfg_arg, sources_arg):
        calls.append("chunking")
        return [
            {"chunk_id": f"chunk-{s.source_id}-{idx}", "source_id": s.source_id}
            for s in sources_arg
            for idx in range(2)
        ]

    def fake_embedding(cfg_arg, root_arg):
        calls.append("embedding")
        assert Path(root_arg) == tmp_path
        return {
            "status": "ok",
            "chunk_count": expected_chunks,
            "embedding_model": cfg_arg["embedding"]["model_name"],
            "dimension": 384,
        }

    def fake_vector_store(cfg_arg, root_arg):
        calls.append("vector_store")
        assert Path(root_arg) == tmp_path
        return {
            "status": "ok",
            "collection_name": cfg_arg["vector_store"]["collection_name"],
            "collection_count": expected_chunks,
        }

    monkeypatch.setattr(pipeline_mod, "run_loading", fake_loading)
    monkeypatch.setattr(pipeline_mod, "run_chunking", fake_chunking)
    monkeypatch.setattr(pipeline_mod, "run_embedding", fake_embedding)
    monkeypatch.setattr(pipeline_mod, "run_vector_store", fake_vector_store)

    ingest = pipeline_mod.run_ingest(cfg, tmp_path)

    assert calls == ["loading", "chunking", "embedding", "vector_store"]
    assert ingest["status"] == "ok"
    assert ingest["counts"] == {
        "sources": len(sources),
        "chunks": expected_chunks,
        "embeddings": expected_chunks,
        "collection_count": expected_chunks,
    }
    assert list(ingest["stages"]) == ["loading", "chunking", "embedding", "vector_store"]
    for stage_info in ingest["stages"].values():
        assert stage_info["status"] == "ok"
        assert stage_info["duration_seconds"] >= 0
    assert ingest["duration_seconds"] >= 0
    assert ingest["config_snapshot"]["embedding"]["model_name"] == (
        cfg["embedding"]["model_name"]
    )

    shared = _read_shared_manifest(tmp_path)
    assert shared["ingest"] == ingest
    assert shared["last_run"]["phase"] == "ingest"
    assert shared["last_run"]["status"] == "ok"
    assert shared["last_run"]["duration_seconds"] == ingest["duration_seconds"]
    for key in ("loading", "chunking", "embedding"):
        assert shared[key] == preexisting[key]


def test_run_ingest_stops_when_loading_is_partial(tmp_path, monkeypatch):
    cfg = _make_cfg(tmp_path)
    sources = load_sources(cfg)
    calls: list[str] = []

    def fake_loading(cfg_arg, sources_arg):
        calls.append("loading")
        records = [
            {"source_id": s.source_id, "status": "ok"} for s in sources_arg[:-1]
        ]
        records.append({"source_id": sources_arg[-1].source_id, "status": "failed"})
        return records

    def unexpected(name):
        def _fail(*args, **kwargs):
            calls.append(name)
            raise AssertionError(f"{name} must not run after loading fails")

        return _fail

    monkeypatch.setattr(pipeline_mod, "run_loading", fake_loading)
    monkeypatch.setattr(pipeline_mod, "run_chunking", unexpected("chunking"))
    monkeypatch.setattr(pipeline_mod, "run_embedding", unexpected("embedding"))
    monkeypatch.setattr(pipeline_mod, "run_vector_store", unexpected("vector_store"))

    with pytest.raises(RuntimeError, match="stage 'loading'"):
        pipeline_mod.run_ingest(cfg, tmp_path)

    assert calls == ["loading"]
    shared = _read_shared_manifest(tmp_path)
    assert shared["ingest"]["status"] == "failed"
    assert shared["ingest"]["failed_stage"] == "loading"
    assert f"4/{len(sources)} sources" in shared["ingest"]["error"]
    assert shared["last_run"]["phase"] == "ingest"
    assert shared["last_run"]["status"] == "failed"
    assert shared["last_run"]["failed_stage"] == "loading"


def test_run_ingest_stops_when_chunking_produces_no_chunks(tmp_path, monkeypatch):
    cfg = _make_cfg(tmp_path)
    sources = load_sources(cfg)
    calls: list[str] = []

    def fake_loading(cfg_arg, sources_arg):
        calls.append("loading")
        return [{"source_id": s.source_id, "status": "ok"} for s in sources_arg]

    def fake_chunking(cfg_arg, sources_arg):
        calls.append("chunking")
        return []

    def unexpected(name):
        def _fail(*args, **kwargs):
            calls.append(name)
            raise AssertionError(f"{name} must not run after chunking fails")

        return _fail

    monkeypatch.setattr(pipeline_mod, "run_loading", fake_loading)
    monkeypatch.setattr(pipeline_mod, "run_chunking", fake_chunking)
    monkeypatch.setattr(pipeline_mod, "run_embedding", unexpected("embedding"))
    monkeypatch.setattr(pipeline_mod, "run_vector_store", unexpected("vector_store"))

    with pytest.raises(RuntimeError, match="stage 'chunking'"):
        pipeline_mod.run_ingest(cfg, tmp_path)

    assert calls == ["loading", "chunking"]
    shared = _read_shared_manifest(tmp_path)
    assert shared["ingest"]["status"] == "failed"
    assert shared["ingest"]["failed_stage"] == "chunking"
    assert "no chunks" in shared["ingest"]["error"].lower()
    assert shared["ingest"]["stages"]["loading"]["status"] == "ok"
    assert "chunking" not in shared["ingest"]["stages"]
    assert shared["last_run"]["status"] == "failed"
    assert shared["last_run"]["failed_stage"] == "chunking"


def test_run_ingest_stops_when_a_stage_raises(tmp_path, monkeypatch):
    cfg = _make_cfg(tmp_path)
    sources = load_sources(cfg)
    calls: list[str] = []

    def fake_loading(cfg_arg, sources_arg):
        calls.append("loading")
        return [{"source_id": s.source_id, "status": "ok"} for s in sources_arg]

    def fake_chunking(cfg_arg, sources_arg):
        calls.append("chunking")
        return [
            {"chunk_id": f"chunk-{s.source_id}", "source_id": s.source_id}
            for s in sources_arg
        ]

    def fake_embedding(cfg_arg, root_arg):
        calls.append("embedding")
        raise RuntimeError("embedding exploded")

    def fake_vector_store(cfg_arg, root_arg):
        calls.append("vector_store")
        raise AssertionError("vector_store must not run after embedding fails")

    monkeypatch.setattr(pipeline_mod, "run_loading", fake_loading)
    monkeypatch.setattr(pipeline_mod, "run_chunking", fake_chunking)
    monkeypatch.setattr(pipeline_mod, "run_embedding", fake_embedding)
    monkeypatch.setattr(pipeline_mod, "run_vector_store", fake_vector_store)

    with pytest.raises(RuntimeError, match="embedding exploded"):
        pipeline_mod.run_ingest(cfg, tmp_path)

    assert calls == ["loading", "chunking", "embedding"]
    shared = _read_shared_manifest(tmp_path)
    assert shared["ingest"]["status"] == "failed"
    assert shared["ingest"]["failed_stage"] == "embedding"
    assert shared["ingest"]["error"] == "embedding exploded"
    assert set(shared["ingest"]["stages"]) == {"loading", "chunking"}
    assert shared["last_run"]["phase"] == "ingest"
    assert shared["last_run"]["status"] == "failed"
    assert shared["last_run"]["failed_stage"] == "embedding"


def test_cli_ingest_command_reports_summary_and_failure(monkeypatch, capsys):
    from groww_faq import cli

    fake_block = {
        "status": "ok",
        "duration_seconds": 1.25,
        "counts": {"sources": 5, "chunks": 97, "embeddings": 97, "collection_count": 97},
        "stages": {
            "loading": {"status": "ok", "ok_count": 5, "source_count": 5, "duration_seconds": 0.4},
            "chunking": {"status": "ok", "chunk_count": 97, "duration_seconds": 0.1},
            "embedding": {
                "status": "ok",
                "chunk_count": 97,
                "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
                "dimension": 384,
                "duration_seconds": 0.5,
            },
            "vector_store": {
                "status": "ok",
                "collection_name": "groww_mf_faq",
                "collection_count": 97,
                "duration_seconds": 0.25,
            },
        },
    }
    monkeypatch.setattr(pipeline_mod, "run_ingest", lambda: fake_block)

    assert cli.main(["ingest"]) == 0
    out = capsys.readouterr().out
    assert "Ingestion pipeline summary (Phases 1–4)" in out
    assert "groww_mf_faq" in out
    assert "97 chunks" in out
    assert "status=ok" in out

    def failing_ingest():
        raise RuntimeError("upstream exploded")

    monkeypatch.setattr(pipeline_mod, "run_ingest", failing_ingest)

    assert cli.main(["ingest"]) == 1
    captured = capsys.readouterr()
    assert "Ingestion failed: upstream exploded" in captured.err
