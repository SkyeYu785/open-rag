"""RAG answer generation: retrieve -> prompt with citations -> LLM."""

from __future__ import annotations

import re
import time
import uuid
from typing import Any

from . import retrieval
from .llm import LLMClient, get_llm
from .text import normalize, snippet

CITATION_RE = re.compile(r"\[(\d{1,2})\]")
REFUSAL_MARKERS = (
    "无法回答",
    "资料不足",
    "没有找到",
    "未提供",
    "无法确定",
    "没有相关信息",
    "无法从资料",
)

SYSTEM_PROMPT = """你是企业知识库问答助手。只能依据用户提供的【资料】回答，禁止使用资料之外的知识。
规则：
1. 每个结论后必须标注来源编号，例如 [1]；可同时引用多个来源 [1][2]。
2. 资料不足以回答时，只输出：根据现有资料无法回答。
3. 数字、日期、金额、条款必须与资料完全一致，不得推测或改写。
4. 用中文回答，先给结论，再给依据，保持简洁。"""

REFUSAL_ANSWER = "根据现有资料无法回答。"


def _source_block(index: int, hit: dict[str, Any], limit: int = 1200) -> str:
    text = hit.get("context") or hit["text"]
    text = normalize(text)
    if len(text) > limit:
        text = text[:limit] + "…"
    header = f"[{index}] 《{hit['doc_name']}》"
    if hit.get("page"):
        header += f" 第 {hit['page']} 页"
    if hit.get("meta", {}).get("heading"):
        header += f" · {hit['meta']['heading']}"
    return f"{header}\n{text}"


def _citations(answer: str, hits: list[dict]) -> list[dict]:
    indices = sorted({int(match) for match in CITATION_RE.findall(answer)})
    citations = []
    for position in indices:
        if not (1 <= position <= len(hits)):
            continue
        hit = hits[position - 1]
        citations.append(
            {
                "index": position,
                "chunk_id": hit["chunk_id"],
                "doc_id": hit["doc_id"],
                "doc_name": hit["doc_name"],
                "page": hit["page"],
                "score": round(float(hit["score"]), 6),
                "preview": snippet(hit["text"], 200),
            }
        )
    return citations


def answer_question(
    kb_id: str,
    query: str,
    *,
    top_k: int = 5,
    mode: str = "hybrid",
    min_score: float | None = None,
    relative_cutoff: float | None = None,
    llm: LLMClient | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()

    hits, total_chunks, retrieve_ms, _ = retrieval.retrieve(
        kb_id,
        query,
        top_k=top_k,
        mode=mode,
        include_context=True,
        min_score=min_score,
        relative_cutoff=relative_cutoff,
    )

    if not hits:
        return {
            "query": query,
            "answer": REFUSAL_ANSWER,
            "refused": True,
            "grounded": False,
            "citations": [],
            "model": None,
            "total_chunks": total_chunks,
            "retrieve_latency_ms": round(retrieve_ms, 2),
            "llm_latency_ms": 0.0,
            "latency_ms": round((time.perf_counter() - started) * 1000, 2),
        }

    client = llm or get_llm()
    sources = "\n\n".join(_source_block(index, hit) for index, hit in enumerate(hits, start=1))
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"【资料】\n{sources}\n\n【问题】\n{query}"},
    ]

    llm_started = time.perf_counter()
    answer = client.chat(messages)
    llm_ms = (time.perf_counter() - llm_started) * 1000

    refused = any(marker in answer for marker in REFUSAL_MARKERS)
    citations = _citations(answer, hits)

    return {
        "query": query,
        "answer": answer,
        "refused": refused,
        "grounded": bool(citations) and not refused,
        "citations": citations,
        "model": client.model,
        "total_chunks": total_chunks,
        "retrieve_latency_ms": round(retrieve_ms, 2),
        "llm_latency_ms": round(llm_ms, 2),
        "latency_ms": round((time.perf_counter() - started) * 1000, 2),
    }
