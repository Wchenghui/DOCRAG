from __future__ import annotations

import json

import pytest

from app.evaluation.judge import AnswerJudge, parse_judge_response


class StubJudgeChat:
    model_name = "stub-judge"

    def __init__(self, response: str) -> None:
        self.response = response
        self.messages: list[dict[str, str]] = []

    def complete(self, messages: list[dict[str, str]]) -> str:
        self.messages = messages
        return self.response

    def stream(self, messages: list[dict[str, str]]):  # pragma: no cover - unused
        raise NotImplementedError


def test_parse_judge_response_accepts_fenced_json() -> None:
    raw = """```json
{"answer_relevance": 0.8, "faithfulness": 0.9, "reason": "基本一致"}
```"""

    result = parse_judge_response(raw)

    assert result.answer_relevance == pytest.approx(0.8)
    assert result.faithfulness == pytest.approx(0.9)
    assert result.reason == "基本一致"
    assert result.error is None


def test_parse_judge_response_clamps_and_handles_missing_fields() -> None:
    result = parse_judge_response('{"answer_relevance": 1.4, "faithfulness": -0.2}')

    assert result.answer_relevance == pytest.approx(1.0)
    assert result.faithfulness == pytest.approx(0.0)

    partial = parse_judge_response('{"answer_relevance": 0.6}')
    assert partial.answer_relevance == pytest.approx(0.6)
    assert partial.faithfulness is None


def test_parse_judge_response_rejects_invalid_json() -> None:
    result = parse_judge_response("模型没有输出 JSON")

    assert result.answer_relevance is None
    assert result.faithfulness is None
    assert result.error


def test_answer_judge_keeps_evidence_beyond_old_context_limit() -> None:
    response = json.dumps(
        {"answer_relevance": 0.7, "faithfulness": 0.6, "reason": "ok"}
    )
    chat = StubJudgeChat(response)
    judge = AnswerJudge(chat)
    evidence = "唯一证据：营业收入为578亿元。"
    context = ("填充内容" * 2200) + evidence

    judge.score(
        question="营业收入是多少？",
        reference_answer="578亿元。",
        answer="营业收入为578亿元。[1]",
        context=context,
    )

    joined = "\n".join(message["content"] for message in chat.messages)
    # 评审必须看到生成模型实际拿到的完整上下文，不能静默截掉尾部证据。
    assert evidence in joined


def test_answer_judge_calls_chat_with_context() -> None:
    response = json.dumps(
        {"answer_relevance": 0.7, "faithfulness": 0.6, "reason": "ok"}
    )
    chat = StubJudgeChat(response)
    judge = AnswerJudge(chat)

    result = judge.score(
        question="营业收入是多少？",
        reference_answer="578亿元。",
        answer="营业收入为578亿元。[1]",
        context="[1] 文件：年报 | 页码：2-2\n营业收入578亿元。",
    )

    assert result.answer_relevance == pytest.approx(0.7)
    assert result.faithfulness == pytest.approx(0.6)
    assert chat.messages
    joined = "\n".join(message["content"] for message in chat.messages)
    assert "578亿元" in joined
    assert "只输出 JSON" in joined
