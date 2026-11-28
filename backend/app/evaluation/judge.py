from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from app.core.logging import get_logger
from app.domain.interfaces import ChatProvider

logger = get_logger(__name__)

JUDGE_SYSTEM_PROMPT = """你是严谨的 RAG 回答评审员。请根据问题、标准答案和参考资料评估回答。
只输出 JSON，不要输出 Markdown 或解释性文字，格式为：
{"answer_relevance": 0.0, "faithfulness": 0.0, "reason": "一句话理由"}
answer_relevance：回答是否直接、完整地解决了问题，取值 0 到 1。
faithfulness：回答中的事实是否都能在参考资料中找到依据，取值 0 到 1；
无依据、与资料矛盾或编造内容都要扣分。"""


@dataclass(frozen=True)
class JudgeResult:
    answer_relevance: float | None
    faithfulness: float | None
    reason: str = ""
    error: str | None = None


def _clamp_score(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return min(max(float(value), 0.0), 1.0)


def parse_judge_response(text: str) -> JudgeResult:
    """从模型输出中提取 JSON；允许模型套用 ```json 代码块。"""
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return JudgeResult(None, None, error="评审模型未返回 JSON")
    try:
        payload = json.loads(text[start : end + 1])
    except json.JSONDecodeError as exc:
        return JudgeResult(None, None, error=f"评审 JSON 解析失败：{exc}")
    if not isinstance(payload, dict):
        return JudgeResult(None, None, error="评审 JSON 不是对象")

    return JudgeResult(
        answer_relevance=_clamp_score(payload.get("answer_relevance")),
        faithfulness=_clamp_score(payload.get("faithfulness")),
        reason=str(payload.get("reason") or ""),
    )


class AnswerJudge:
    """使用当前 ChatProvider 自动计算 Answer Relevance 和 Faithfulness。"""

    def __init__(self, chat: ChatProvider) -> None:
        self.chat = chat

    def score(
        self,
        *,
        question: str,
        reference_answer: str,
        answer: str,
        context: str,
    ) -> JudgeResult:
        messages = [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"问题：\n{question}\n\n"
                    f"标准答案：\n{reference_answer or '（未提供）'}\n\n"
                    f"参考资料：\n{context}\n\n"
                    f"待评估回答：\n{answer}"
                ),
            },
        ]
        try:
            response = self.chat.complete(messages)
        except Exception as exc:  # noqa: BLE001 - 评审失败不影响评测主流程
            logger.warning("answer judge failed: %s", exc)
            return JudgeResult(None, None, error=f"评审调用失败：{exc}")
        return parse_judge_response(response)
