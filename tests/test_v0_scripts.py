"""Offline smoke test for v0_ingest and v0_query using in-memory Qdrant and mocked APIs."""

from __future__ import annotations

from types import SimpleNamespace

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from scripts.v0_ingest import COLLECTION_NAME, split_fixed
from scripts.v0_query import run_query
from src.config import Settings


class _FakeEmbedClient:
    def __init__(self) -> None:
        self.embeddings = SimpleNamespace(create=self._create)

    def _create(self, model: str, input: str | list[str]) -> SimpleNamespace:
        texts = [input] if isinstance(input, str) else input
        data = [
            SimpleNamespace(embedding=[1.0, 0.0, 0.0] if "OOM" in t else [0.0, 1.0, 0.0])
            for t in texts
        ]
        return SimpleNamespace(data=data)


class _FakeLLMClient:
    def __init__(self) -> None:
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, model: str, messages: list[dict[str, str]], temperature: float) -> SimpleNamespace:
        user_msg = messages[-1]["content"]
        assert "oom_playbook.md" in user_msg
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="请开启梯度检查点。来源：oom_playbook.md"))]
        )


def test_split_fixed_window_and_overlap() -> None:
    chunks = split_fixed("a" * 1000, size=500, overlap=50)
    assert len(chunks) == 3
    assert len(chunks[0]) == 500
    assert len(chunks[1]) == 500
    assert len(chunks[2]) == 100


def test_v0_query_end_to_end_in_memory_qdrant(capsys) -> None:
    qdrant = QdrantClient(":memory:")
    qdrant.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=3, distance=Distance.COSINE),
    )
    qdrant.upsert(
        collection_name=COLLECTION_NAME,
        points=[
            PointStruct(id=1, vector=[1.0, 0.0, 0.0], payload={"source": "oom_playbook.md", "text": "遇到显存 OOM 请开启梯度检查点。"}),
            PointStruct(id=2, vector=[0.0, 1.0, 0.0], payload={"source": "cluster_quota.md", "text": "研发集群默认单任务最多申请 8 张卡。"}),
        ],
    )

    settings = Settings(_env_file=None)
    answer = run_query("如何解决 OOM？", settings, _FakeEmbedClient(), _FakeLLMClient(), qdrant)
    captured = capsys.readouterr().out

    assert "oom_playbook.md" in captured
    assert "[Top-1]" in captured
    assert "梯度检查点" in answer
