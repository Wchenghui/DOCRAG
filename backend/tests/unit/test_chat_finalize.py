from __future__ import annotations

from app.api.chat import _is_unable_to_answer


def test_unable_to_answer_variants_match() -> None:
    assert _is_unable_to_answer("无法回答。")
    assert _is_unable_to_answer("无法回答")
    assert _is_unable_to_answer("根据所给文档无法回答。")
    assert _is_unable_to_answer("很抱歉，根据所给文档，无法回答。")
    assert _is_unable_to_answer("根据参考资料无法回答该问题。")
    assert _is_unable_to_answer("**无法回答**。")


def test_normal_answers_are_not_matched() -> None:
    assert not _is_unable_to_answer("根据文档 [1]，2024 年营业收入为 578 亿元。")
    assert not _is_unable_to_answer("关于营收无法回答，但净利润见 [2]。")
    assert not _is_unable_to_answer("")
