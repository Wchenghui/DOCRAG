from __future__ import annotations

import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

FRONTEND_DIR = Path(__file__).resolve().parents[1]
if str(FRONTEND_DIR) not in sys.path:
    sys.path.insert(0, str(FRONTEND_DIR))

from api_client import ApiClient


@pytest.fixture
def configured_client(monkeypatch: pytest.MonkeyPatch) -> None:
    config = {
        "models": {
            "embedding": {"name": "text-embedding-v4", "dimension": 1024},
            "chat": {"name": "qwen3.8-flash"},
            "reranker": {"name": "qwen3-rerank"},
            "vision": {"name": "qwen3-vl-plus"},
            "judge": {"name": "cs-deepseek-v4-pro-0813"},
        },
        "parser": {"mode": "local"},
        "capabilities": {
            "mineru_online_configured": True,
            "mineru_local_available": True,
            "models_configured": True,
        },
    }
    monkeypatch.setattr(ApiClient, "health", lambda self: {"version": "0.1.0"})
    monkeypatch.setattr(ApiClient, "get_config", lambda self: config)
    monkeypatch.setattr(ApiClient, "list_documents", lambda self: [])


def test_sidebar_shows_all_configured_models(configured_client) -> None:
    at = AppTest.from_file(FRONTEND_DIR / "app.py", default_timeout=10).run()

    assert not at.exception
    captions = [caption.value for caption in at.sidebar.caption]
    start = captions.index("Embedding：text-embedding-v4（1024 维）")
    assert captions[start : start + 5] == [
        "Embedding：text-embedding-v4（1024 维）",
        "Chat：qwen3.8-flash",
        "Rerank：qwen3-rerank",
        "图片增强 Vision：qwen3-vl-plus",
        "评测 Judge：cs-deepseek-v4-pro-0813",
    ]
