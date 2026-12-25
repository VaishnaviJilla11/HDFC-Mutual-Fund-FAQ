"""Tests for Phase 3 — Data Embedding."""

from __future__ import annotations

import copy
import hashlib
import json

import numpy as np
import pytest

from groww_faq.config import ROOT, load_config
from groww_faq.ingestion.embedder import Embedder, run_embedding


def _read_jsonl(path):
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_phase3_saved_artifacts_are_aligned():
    cfg = load_config()
    chunks = _read_jsonl(ROOT / "data/phase2_chunking/chunks.jsonl")
    embeddings = np.load(ROOT / "data/phase3_embeddings/embeddings.npy")
    records = _read_jsonl(ROOT / "data/phase3_embeddings/embedding_records.jsonl")
    manifest = json.loads(
        (ROOT / "data/phase3_embeddings/embedding_manifest.json").read_text(encoding="utf-8")
    )

    assert embeddings.shape == (len(chunks), 384)
    assert embeddings.dtype == np.float32
    assert np.isfinite(embeddings).all()
    norms = np.linalg.norm(embeddings, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-3)

    assert manifest["status"] == "ok"
    assert manifest["embedding_model"] == cfg["embedding"]["model_name"]
    assert manifest["dimension"] == 384
    assert manifest["chunk_count"] == len(chunks)
    assert manifest["normalize_embeddings"] is True
    assert manifest["dtype"] == "float32"

    chunks_path = ROOT / "data/phase2_chunking/chunks.jsonl"
    expected_hash = hashlib.sha256(chunks_path.read_bytes()).hexdigest()
    assert manifest["chunks_content_hash"] == expected_hash

    assert len(records) == len(chunks)
    for idx, (record, chunk) in enumerate(zip(records, chunks)):
        assert record["row_index"] == idx
        assert record["chunk_id"] == chunk["chunk_id"]
        assert record["source_url"] == chunk["source_url"]
        assert record["embedding_model"] == manifest["embedding_model"]

    shared_manifest = json.loads(
        (ROOT / "data/manifest.json").read_text(encoding="utf-8")
    )
    assert shared_manifest["embedding"]["status"] == "ok"
    assert shared_manifest["embedding"]["dimension"] == 384
    assert shared_manifest["embedding"]["chunk_count"] == len(chunks)
    # Later ingestion stages (vector store / full ingest) may advance last_run.
    assert shared_manifest["last_run"]["status"] == "ok"
    assert shared_manifest["last_run"]["phase"] in {"embedding", "vector_store", "ingest"}
    # Earlier stage blocks survive the embedding manifest merge.
    assert shared_manifest["loading"]["status"] == "ok"
    assert shared_manifest["chunking"]["status"] == "ok"


def test_embedder_encodes_batch_and_single_query_consistently():
    cfg = load_config()
    embedder = Embedder(cfg, ROOT)
    vectors = embedder.encode(["Expense ratio", "Exit load"])
    assert vectors.shape == (2, 384)
    assert vectors.dtype == np.float32
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-3)

    single = embedder.encode(["Expense ratio"])
    assert single.shape == (1, 384)
    assert np.allclose(vectors[0], single[0], atol=1e-5)

    empty = embedder.encode([])
    assert empty.shape[0] == 0


def test_run_embedding_writes_aligned_artifacts_and_merges_manifest(tmp_path, monkeypatch):
    import groww_faq.ingestion.embedder as embedder_mod

    cfg = copy.deepcopy(load_config())
    cfg["paths"]["data_dir"] = "data"
    cfg["paths"]["phase2_dir"] = "data/phase2_chunking"
    cfg["paths"]["phase3_dir"] = "data/phase3_embeddings"
    cfg["embedding"]["model_name"] = "test/fake-embedding-model"
    cfg["embedding"]["batch_size"] = 2

    chunks = [
        {
            "chunk_id": "chunk-aaa",
            "source_url": "https://groww.in/mutual-funds/demo-a",
            "text": "HDFC Demo A — Expense ratio: 1.00%.",
        },
        {
            "chunk_id": "chunk-bbb",
            "source_url": "https://groww.in/mutual-funds/demo-b",
            "text": "HDFC Demo B — Exit load: Nil.",
        },
        {
            "chunk_id": "chunk-ccc",
            "source_url": "https://groww.in/mutual-funds/demo-a",
            "text": "HDFC Demo A — Fund benchmark: NIFTY 100 Total Return Index.",
        },
    ]
    phase2_dir = tmp_path / "data/phase2_chunking"
    phase2_dir.mkdir(parents=True)
    (phase2_dir / "chunks.jsonl").write_text(
        "\n".join(json.dumps(c, ensure_ascii=False) for c in chunks) + "\n",
        encoding="utf-8",
    )
    existing_manifest = {
        "last_run": {"phase": "chunking", "status": "ok"},
        "loading": {"status": "ok", "source_count": 5},
        "chunking": {"status": "ok", "chunk_count": len(chunks)},
    }
    (tmp_path / "data/manifest.json").write_text(
        json.dumps(existing_manifest, indent=2), encoding="utf-8"
    )

    class FakeEmbedder:
        def __init__(self, cfg_arg, root_arg):
            e = cfg_arg["embedding"]
            self.model_name = e["model_name"]
            self.normalize = bool(e["normalize_embeddings"])
            self.batch_size = int(e["batch_size"])
            self.device = str(e.get("device", "cpu"))
            self.model_revision = "fake-rev-1"

        def encode(self, texts):
            arr = np.zeros((len(texts), 4), dtype=np.float32)
            for idx, text in enumerate(texts):
                arr[idx] = [float(len(text)), float(idx), 1.0, 2.0]
            return arr

    monkeypatch.setattr(embedder_mod, "Embedder", FakeEmbedder)

    manifest = run_embedding(cfg, tmp_path)
    out_dir = tmp_path / "data/phase3_embeddings"
    vectors = np.load(out_dir / "embeddings.npy")
    records = _read_jsonl(out_dir / "embedding_records.jsonl")
    disk_manifest = json.loads(
        (out_dir / "embedding_manifest.json").read_text(encoding="utf-8")
    )

    assert vectors.shape == (3, 4)
    assert vectors.dtype == np.float32
    assert vectors[0, 0] == float(len(chunks[0]["text"]))
    assert disk_manifest == manifest
    assert manifest["embedding_model"] == "test/fake-embedding-model"
    assert manifest["dimension"] == 4
    assert manifest["chunk_count"] == 3
    assert manifest["model_revision"] == "fake-rev-1"
    assert manifest["chunks_content_hash"] == hashlib.sha256(
        (phase2_dir / "chunks.jsonl").read_bytes()
    ).hexdigest()

    assert [r["chunk_id"] for r in records] == [c["chunk_id"] for c in chunks]
    assert [r["row_index"] for r in records] == [0, 1, 2]
    assert all(r["embedding_model"] == "test/fake-embedding-model" for r in records)

    shared = json.loads((tmp_path / "data/manifest.json").read_text(encoding="utf-8"))
    assert shared["loading"] == existing_manifest["loading"]
    assert shared["chunking"] == existing_manifest["chunking"]
    assert shared["last_run"]["phase"] == "embedding"
    assert shared["last_run"]["status"] == "ok"
    assert shared["embedding"]["status"] == "ok"
    assert shared["embedding"]["dimension"] == 4
    assert shared["embedding"]["chunk_count"] == 3


def test_run_embedding_fails_cleanly_without_chunks(tmp_path):
    cfg = copy.deepcopy(load_config())
    cfg["paths"]["data_dir"] = "data"
    cfg["paths"]["phase2_dir"] = "data/phase2_chunking"
    cfg["paths"]["phase3_dir"] = "data/phase3_embeddings"
    (tmp_path / "data").mkdir(parents=True)
    (tmp_path / "data/manifest.json").write_text(
        json.dumps({"loading": {"status": "ok"}}), encoding="utf-8"
    )

    with pytest.raises(RuntimeError, match="No chunks found"):
        run_embedding(cfg, tmp_path)

    shared = json.loads((tmp_path / "data/manifest.json").read_text(encoding="utf-8"))
    assert shared["loading"] == {"status": "ok"}
    assert shared["embedding"]["status"] == "failed"
    assert shared["last_run"]["phase"] == "embedding"
    assert shared["last_run"]["status"] == "failed"
