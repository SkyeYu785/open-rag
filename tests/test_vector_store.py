from __future__ import annotations

import numpy as np
import pytest
from conftest import SAMPLE, upload

from openrag.services import retrieval
from openrag.services.embedding import get_embedder
from openrag.services.vector_store import (
    ChromaVectorStore,
    MemoryVectorStore,
    VectorRecord,
    get_vector_store,
)


def test_memory_store_is_the_default(client, kb):
    upload(client, kb["id"], "E-201.md", SAMPLE)
    store = get_vector_store()

    assert isinstance(store, MemoryVectorStore)
    vector = get_embedder().embed_query("最大工作压力")
    hits = store.query(kb["id"], vector, 3)
    assert hits
    assert all(isinstance(chunk_id, str) for chunk_id, _ in hits)


def test_memory_store_invalidates_after_change(client, kb):
    upload(client, kb["id"], "E-201.md", SAMPLE)
    store = get_vector_store()
    vector = get_embedder().embed_query("机械密封")
    assert store.query(kb["id"], vector, 5)

    retrieval.invalidate(kb["id"])
    assert store.query(kb["id"], vector, 5)


def test_chroma_store_roundtrip_and_delete(tmp_path):
    pytest.importorskip("chromadb")

    store = ChromaVectorStore(
        path=str(tmp_path / "chroma"), url="", collection="openrag_test"
    )
    records = [
        VectorRecord(
            id="c1",
            text="机械密封的安全库存是 12 套",
            embedding=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            metadata={"kb_id": "kb1", "doc_id": "d1", "parent_id": "p1", "page": 1, "ordinal": 0},
        ),
        VectorRecord(
            id="c2",
            text="每天工作 8 小时",
            embedding=np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
            metadata={"kb_id": "kb1", "doc_id": "d1", "parent_id": "p1", "page": 1, "ordinal": 1},
        ),
        VectorRecord(
            id="c3",
            text="另一个知识库的文档",
            embedding=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            metadata={"kb_id": "kb2", "doc_id": "d2", "parent_id": "", "page": 1, "ordinal": 0},
        ),
    ]
    store.upsert(records)

    hits = store.query("kb1", np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), 3)
    assert [chunk_id for chunk_id, _ in hits] == ["c1", "c2"]
    assert hits[0][1] > hits[1][1]

    store.delete("kb1", "d1")
    assert store.query("kb1", np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), 3) == []
