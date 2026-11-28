from __future__ import annotations

import json

import pytest

from app.domain.schemas import EvaluationEvidence, EvaluationSample
from app.evaluation.datasets import (
    dataset_hash,
    dataset_path,
    list_datasets,
    load_dataset,
    save_dataset,
)


def _sample(sample_id: str, page: int = 1) -> EvaluationSample:
    return EvaluationSample(
        sample_id=sample_id,
        document_id="doc_test",
        question=f"问题 {sample_id}？",
        answer=f"答案 {sample_id}",
        evidence=[EvaluationEvidence(page_start=page, page_end=page, text="证据")],
        question_type="detail",
    )


def test_save_and_load_dataset_round_trip(test_settings) -> None:
    samples = [_sample("q_001", 1), _sample("q_002", 2)]

    summary = save_dataset(test_settings, "金融问答", samples)

    assert summary.name == "金融问答"
    assert summary.sample_count == 2
    assert summary.dataset_hash == dataset_hash(samples)
    loaded = load_dataset(test_settings, "金融问答")
    assert [sample.sample_id for sample in loaded] == ["q_001", "q_002"]
    assert loaded[0].evidence[0].text == "证据"
    assert dataset_path(test_settings, "金融问答").is_file()


def test_append_rejects_duplicate_sample_ids(test_settings) -> None:
    save_dataset(test_settings, "demo", [_sample("q_001")])

    with pytest.raises(ValueError, match="重复"):
        save_dataset(test_settings, "demo", [_sample("q_001")], append=True)

    merged = save_dataset(
        test_settings, "demo", [_sample("q_002")], append=True
    )
    assert merged.sample_count == 2


def test_replace_mode_overwrites_dataset(test_settings) -> None:
    save_dataset(test_settings, "demo", [_sample("q_001"), _sample("q_002")])

    summary = save_dataset(test_settings, "demo", [_sample("q_003")], append=False)

    assert summary.sample_count == 1
    assert [sample.sample_id for sample in load_dataset(test_settings, "demo")] == [
        "q_003"
    ]


def test_dataset_name_is_validated(test_settings) -> None:
    for name in ("", "../escape", "a/b", ".hidden"):
        with pytest.raises(ValueError, match="数据集名称"):
            dataset_path(test_settings, name)


def test_dataset_hash_is_order_independent(test_settings) -> None:
    first = [_sample("q_001"), _sample("q_002")]
    second = [_sample("q_002"), _sample("q_001")]

    assert dataset_hash(first) == dataset_hash(second)


def test_list_datasets_reports_summaries(test_settings) -> None:
    save_dataset(test_settings, "one", [_sample("q_001")])
    save_dataset(test_settings, "two", [_sample("q_001"), _sample("q_002")])

    summaries = {summary.name: summary for summary in list_datasets(test_settings)}

    assert set(summaries) == {"one", "two"}
    assert summaries["two"].sample_count == 2


def test_corrupted_jsonl_reports_line_number(test_settings) -> None:
    path = dataset_path(test_settings, "broken")
    path.parent.mkdir(parents=True, exist_ok=True)
    valid = json.dumps(_sample("q_001").model_dump(mode="json"), ensure_ascii=False)
    path.write_text(valid + "\nnot-json\n", encoding="utf-8")

    with pytest.raises(ValueError, match="第 2 行"):
        load_dataset(test_settings, "broken")
