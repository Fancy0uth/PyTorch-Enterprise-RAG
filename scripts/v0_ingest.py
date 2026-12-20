"""Minimal v0 ingestion script: fixed-size chunking + dense vectors into Qdrant."""

from __future__ import annotations

import sys
from pathlib import Path

from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_settings

COLLECTION_NAME = "v0_baseline"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
BATCH_SIZE = 32


def split_fixed(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Slice raw text into overlapping fixed-character windows."""
    cleaned = text.strip()
    if not cleaned:
        return []
    step = max(1, size - overlap)
    return [chunk.strip() for i in range(0, len(cleaned), step) if (chunk := cleaned[i : i + size].strip())]


def embed_texts(client: OpenAI, model: str, texts: list[str]) -> list[list[float]]:
    """Call OpenAI-compatible /embeddings endpoint in batches."""
    vectors: list[list[float]] = []
    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start : start + BATCH_SIZE]
        resp = client.embeddings.create(model=model, input=batch)
        vectors.extend(item.embedding for item in resp.data)
    return vectors


def main() -> None:
    settings = get_settings()
    api_key = settings.embedding_api_key.get_secret_value()
    if not api_key:
        raise SystemExit("缺少 EMBEDDING_API_KEY，请先复制 .env.example 为 .env 并填入密钥。")

    policy_dir = settings.raw_docs_dir / "internal_policy"
    md_files = sorted(policy_dir.glob("*.md"))
    if not md_files:
        raise SystemExit(f"未在 {policy_dir} 找到任何 .md 文档，请先放入 internal_policy 文档。")

    records: list[dict[str, object]] = []
    for md_path in md_files:
        content = md_path.read_text(encoding="utf-8")
        for idx, chunk in enumerate(split_fixed(content)):
            records.append({"source": md_path.name, "chunk_index": idx, "text": chunk})

    print(f"[v0_ingest] 读取 {len(md_files)} 篇文档，硬切分为 {len(records)} 个切片（500字 / 重叠50字）。")

    embed_client = OpenAI(base_url=settings.embedding_base_url, api_key=api_key)
    vectors = embed_texts(embed_client, settings.embedding_model, [str(r["text"]) for r in records])
    vector_dim = len(vectors[0])

    qdrant = QdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key.get_secret_value() or None,
    )
    if qdrant.collection_exists(COLLECTION_NAME):
        qdrant.delete_collection(COLLECTION_NAME)
    qdrant.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=vector_dim, distance=Distance.COSINE),
    )

    points = [
        PointStruct(id=i, vector=vec, payload=rec)
        for i, (vec, rec) in enumerate(zip(vectors, records, strict=True), start=1)
    ]
    qdrant.upsert(collection_name=COLLECTION_NAME, points=points)
    print(f"[v0_ingest] 已写入 {len(points)} 条向量（dim={vector_dim}）至 Qdrant 集合 `{COLLECTION_NAME}`。")


if __name__ == "__main__":
    main()
