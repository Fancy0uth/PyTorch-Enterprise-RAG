"""Minimal v0 query script: Top-3 dense vector search + basic LLM generation."""

from __future__ import annotations

import sys
from pathlib import Path

from openai import OpenAI
from qdrant_client import QdrantClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import Settings, get_settings

COLLECTION_NAME = "v0_baseline"
TOP_K = 3


def run_query(
    question: str,
    settings: Settings,
    embed_client: OpenAI,
    llm_client: OpenAI,
    qdrant: QdrantClient,
) -> str:
    """Embed question, retrieve Top-3 chunks, print hits, and generate an answer."""
    q_vec = embed_client.embeddings.create(model=settings.embedding_model, input=question).data[0].embedding
    hits = qdrant.query_points(collection_name=COLLECTION_NAME, query=q_vec, limit=TOP_K).points

    print("\n" + "=" * 72)
    print(f"问题：{question}")
    print("=" * 72)
    if not hits:
        print("未检索到任何相关片段，请先运行 scripts/v0_ingest.py 入库。")
        return ""

    context_blocks: list[str] = []
    for rank, hit in enumerate(hits, start=1):
        payload = hit.payload or {}
        source = str(payload.get("source", "unknown"))
        text = str(payload.get("text", ""))
        print(f"\n[Top-{rank}] 来源：{source} | 相似度：{hit.score:.4f}")
        print("-" * 72)
        print(text)
        context_blocks.append(f"[{rank}] 来源文件：{source}\n{text}")

    prompt = (
        "请严格依据以下检索到的参考资料回答用户问题；如果资料中未提及，请直接说明。\n"
        "回答末尾请列出参考的文件名。\n\n"
        f"参考资料：\n{chr(10).join(context_blocks)}\n\n"
        f"用户问题：{question}"
    )
    resp = llm_client.chat.completions.create(
        model=settings.llm_model,
        messages=[
            {"role": "system", "content": "你是企业内部研发知识库助手，回答需简洁准确、忠于参考资料。"},
            {"role": "user", "content": prompt},
        ],
        temperature=0.1,
    )
    answer = resp.choices[0].message.content or ""
    print("\n" + "=" * 72)
    print("LLM 最终回答：")
    print("=" * 72)
    print(answer)
    return answer


def main() -> None:
    settings = get_settings()
    embed_key = settings.embedding_api_key.get_secret_value()
    llm_key = settings.llm_api_key.get_secret_value()
    if not embed_key or not llm_key:
        raise SystemExit("缺少 EMBEDDING_API_KEY 或 LLM_API_KEY，请先检查 .env 配置。")

    embed_client = OpenAI(base_url=settings.embedding_base_url, api_key=embed_key)
    llm_client = OpenAI(base_url=settings.llm_base_url, api_key=llm_key)
    qdrant = QdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key.get_secret_value() or None,
    )

    if len(sys.argv) > 1:
        run_query(" ".join(sys.argv[1:]).strip(), settings, embed_client, llm_client, qdrant)
        return

    print("进入 v0 交互问答模式（输入 exit / quit 退出）：")
    while True:
        question = input("\n请输入问题 > ").strip()
        if not question or question.lower() in {"exit", "quit", "q"}:
            break
        run_query(question, settings, embed_client, llm_client, qdrant)


if __name__ == "__main__":
    main()
