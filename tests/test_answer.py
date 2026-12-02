from __future__ import annotations

from conftest import SAMPLE, upload

from openrag.services.answer import (
    _extract_evidence,
    _retry_is_grounded,
)
from openrag.services.llm import LLMUnavailable


class FakeLLM:
    model = "fake-llm"

    def __init__(self, answer: str) -> None:
        self.answer = answer
        self.calls = 0

    def chat(self, messages, **kwargs) -> str:
        self.calls += 1
        return self.answer


def test_answer_returns_citations(client, kb, monkeypatch):
    upload(client, kb["id"], "E-201.md", SAMPLE)
    fake = FakeLLM("E-201 的最大工作压力是 0.8MPa [1]。")
    monkeypatch.setattr("openrag.services.answer.get_llm", lambda: fake)

    payload = client.post(
        "/v1/answer",
        json={"kb_id": kb["id"], "query": "E-201 最大工作压力是多少？", "top_k": 3},
    ).json()

    assert payload["refused"] is False
    assert payload["grounded"] is True
    assert "0.8MPa" in payload["answer"]
    assert payload["citations"]
    assert payload["citations"][0]["doc_name"] == "E-201.md"
    assert fake.calls == 1


def test_answer_refuses_when_knowledge_base_is_empty(client, kb, monkeypatch):
    def boom():
        raise AssertionError("LLM must not be called when there are no hits")

    monkeypatch.setattr("openrag.services.answer.get_llm", boom)

    payload = client.post(
        "/v1/answer", json={"kb_id": kb["id"], "query": "公司 CEO 是谁？"}
    ).json()

    assert payload["refused"] is True
    assert payload["grounded"] is False
    assert payload["citations"] == []
    assert "无法回答" in payload["answer"]


def test_answer_marks_llm_refusal(client, kb, monkeypatch):
    upload(client, kb["id"], "E-201.md", SAMPLE)
    fake = FakeLLM("根据现有资料无法回答。")
    monkeypatch.setattr("openrag.services.answer.get_llm", lambda: fake)

    payload = client.post(
        "/v1/answer", json={"kb_id": kb["id"], "query": "2026 年的营收目标是多少？"}
    ).json()

    assert payload["refused"] is True
    assert payload["grounded"] is False
    assert payload["citations"] == []


def test_extract_evidence_stops_before_answer():
    text = "证据：期末研发人员总数412人，占员工总数的38.4%。\n答案：412人[1]"
    assert _extract_evidence(text) == "期末研发人员总数412人，占员工总数的38.4%。"


def test_retry_guard_rejects_computed_numbers():
    sources = "期末研发人员总数412人，占员工总数的38.4%。"
    evidence = "期末研发人员总数412人，占员工总数的38.4%。"

    assert _retry_is_grounded("412人[1]", evidence, sources, "研发人员总数")
    assert _retry_is_grounded("2024年研发人员总数是412人[1]", evidence, sources, "2024年研发人员总数")
    # 412 / (1 - 38.4%) ≈ 657 is a computation, not a quote
    assert not _retry_is_grounded("657人[1]", evidence, sources, "员工总人数")


def test_answer_returns_503_when_llm_is_down(client, kb, monkeypatch):
    upload(client, kb["id"], "E-201.md", SAMPLE)

    def unavailable():
        raise LLMUnavailable("LLM 调用失败：connection refused")

    monkeypatch.setattr("openrag.services.answer.get_llm", unavailable)

    response = client.post(
        "/v1/answer", json={"kb_id": kb["id"], "query": "最大工作压力"}
    )
    assert response.status_code == 503
    assert "LLM" in response.json()["detail"]
