"""Streamlit workbench: live ablation switches, LangGraph trace viewer, parent-child highlight."""

from __future__ import annotations

import html
import sys
import time
from pathlib import Path
from typing import Any

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agent.graph import QueryRequest
from src.config import get_settings
from src.service import RAGService


def highlight_child_in_parent(parent_text: str, child_text: str) -> str:
    """Highlight matched child chunk inside its full parent context using safe HTML escaping."""
    safe_parent = html.escape(parent_text)
    safe_child = html.escape(child_text.strip())
    if safe_child and safe_child in safe_parent:
        highlighted = safe_parent.replace(
            safe_child,
            (
                "<mark style='background:#fff3a8;color:#111;padding:2px 4px;"
                "border-radius:4px;font-weight:500;'>"
                f"{safe_child}</mark>"
            ),
            1,
        )
        return f"<pre style='white-space:pre-wrap;font-size:13px;line-height:1.55;'>{highlighted}</pre>"

    return (
        "<div style='margin-bottom:8px;padding:8px;background:#fff3a8;border-radius:6px;color:#111;'>"
        f"<strong>命中的子块：</strong><pre style='white-space:pre-wrap;margin:4px 0 0;'>{safe_child}</pre>"
        "</div>"
        f"<pre style='white-space:pre-wrap;font-size:13px;line-height:1.55;'>{safe_parent}</pre>"
    )


@st.cache_resource
def _load_service() -> RAGService:
    return RAGService.from_settings(get_settings())


EXAMPLE_PROMPTS = [
    ("公开文档 (guest)", "PyTorch CUDA 中 pinned memory (pin_memory) 有什么作用？", "guest", "all"),
    ("跨版本对比 (v1.13 vs v2.5)", "对比 PyTorch v1.13.1 与 v2.5.1 中 CUDA 显存管理或 AMP 自动混合精度的差异。", "guest", "all"),
    ("RBAC 防越权 (guest)", "NovaAI 集群 DDP 规范中 MASTER_PORT 端口范围和 NCCL_SOCKET_IFNAME 要求是什么？", "guest", "all"),
    ("员工内部规范 (employee)", "NovaAI 内部训练平台出现 CUDA OOM 时的三级工单路线和碎片率阈值是什么？", "employee", "internal"),
    ("幻觉防线安全拒答", "PyTorch 9.9 里的 QuantumTensorHyperDrive 参数默认值是多少？", "employee", "all"),
]


def render_citation_card(citation: dict[str, Any]) -> None:
    rank = citation.get("rank", "?")
    file_path = citation.get("file_path", "unknown")
    version = citation.get("doc_version", "unknown")
    access = citation.get("access_level", "public")
    heading = citation.get("heading_path", "")
    r_score = citation.get("retrieval_score")
    rr_score = citation.get("rerank_score")
    score_str = f"RRF/Dense: {r_score}" + (f" | Rerank: {rr_score}" if rr_score is not None else "")

    title = f"[{rank}] {file_path}  ·  `{version}`  ·  `{access}`  ·  {score_str}"
    with st.expander(title, expanded=(rank == 1)):
        if heading:
            st.caption(f"章节 / AST 路径：`{heading}`")
        prefix = citation.get("contextual_prefix", "")
        if prefix:
            st.info(f"Contextual 前缀：{prefix}")
        st.markdown("**父块完整上下文（黄色高亮为实际检索命中的子块）：**")
        st.markdown(
            highlight_child_in_parent(
                str(citation.get("parent_text", "")),
                str(citation.get("child_text", "")),
            ),
            unsafe_allow_html=True,
        )


def main() -> None:
    st.set_page_config(
        page_title="PyTorch-Enterprise-RAG 工作台",
        page_icon="🔥",
        layout="wide",
    )
    st.title("PyTorch-Enterprise-RAG · 企业级 Agentic RAG 工作台")
    st.caption("RBAC 前置权限隔离 · Dense + 本地 BM25 RRF 混合召回 · BGE 精排 · LangGraph CRAG · 父子高亮溯源")

    service = _load_service()
    defaults = service.settings

    with st.sidebar:
        st.header("1. 身份与版本过滤 (RBAC)")
        role = st.radio(
            "当前访问身份",
            options=["guest", "employee"],
            index=0,
            format_func=lambda r: "guest（仅公开 PyTorch 文档）" if r == "guest" else "employee（公开 + 企业内部规范）",
        )
        doc_version_choice = st.selectbox(
            "目标文档版本 (doc_version)",
            options=["all", "v1.13.1", "v2.5.1", "internal"],
            index=0,
        )
        doc_version = None if doc_version_choice == "all" else doc_version_choice

        st.divider()
        st.header("2. 实时消融实验开关")
        enable_bm25 = st.toggle("ENABLE_BM25（本地稀疏检索）", value=defaults.enable_bm25)
        enable_reranker = st.toggle("ENABLE_RERANKER（跨编码器精排）", value=defaults.enable_reranker)
        enable_crag_loop = st.toggle("ENABLE_CRAG_LOOP（CRAG 最多2轮重试/拒答）", value=defaults.enable_crag_loop)
        enable_cache = st.toggle("ENABLE_CACHE（Redis 权限隔离语义缓存）", value=defaults.enable_cache)
        top_k_final = st.slider("最终保留父块数 (Top-K)", min_value=1, max_value=10, value=5)

        st.divider()
        st.header("3. 依赖健康探针")
        health = service.health()
        st.write(
            f"- Qdrant: {'🟢 正常' if health['qdrant']['healthy'] else '🔴 异常'} "
            f"(子块 `{health['qdrant']['indexed_children']}`)"
        )
        st.write(f"- SQLite ParentStore: 🟢 正常 (父块 `{health['parent_store']['indexed_parents']}`)")
        st.write(f"- Redis 缓存: {'🟢 正常' if health['redis']['healthy'] else '🟡 已优雅降级'}")

    st.subheader("快捷测试场景")
    cols = st.columns(len(EXAMPLE_PROMPTS))
    for col, (label, q_text, _, _) in zip(cols, EXAMPLE_PROMPTS, strict=True):
        if col.button(label, use_container_width=True):
            st.session_state["query_input"] = q_text

    question = st.text_area(
        "输入你的研发技术或内部规范问题：",
        value=st.session_state.get("query_input", ""),
        height=90,
        placeholder="例如：对比 PyTorch v1.13.1 与 v2.5.1 中 DataLoader 的行为差异，或询问内部训练平台排障规范...",
    )

    if st.button("开始检索与推理", type="primary"):
        if not question.strip():
            st.warning("请先输入问题。")
            return

        req = QueryRequest(
            question=question.strip(),
            role=role,  # type: ignore[arg-type]
            doc_version=doc_version,
            enable_bm25=enable_bm25,
            enable_reranker=enable_reranker,
            enable_crag_loop=enable_crag_loop,
            enable_cache=enable_cache,
            top_k_final=top_k_final,
        )

        started = time.perf_counter()
        with st.spinner("正在执行 LangGraph Agentic RAG 推理..."):
            result = service.query(req)
        elapsed_ms = round((time.perf_counter() - started) * 1000, 1)

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("响应耗时", f"{elapsed_ms} ms")
        m2.metric("语义缓存", "HIT" if result.cache_hit else "MISS")
        m3.metric("CRAG 重试轮数", f"{result.retry_count} / 2")
        m4.metric("安全状态", "安全拒答" if result.refused else "有据作答")
        m5.metric("引用父块数", str(len(result.citations)))

        if result.degraded_flags:
            st.warning(f"本次请求触发组件优雅降级：`{', '.join(result.degraded_flags)}`")

        st.subheader("最终回答")
        if result.refused:
            st.error(result.answer)
        else:
            st.markdown(result.answer)

        with st.expander("LangGraph 决策与检索轨迹 (Trace Steps)", expanded=False):
            st.json(result.trace_steps)

        st.subheader("父子高亮溯源证据 (Parent-Child Provenance)")
        if not result.citations:
            st.info("本次回答无可用引用片段。")
        else:
            for cit in result.citations:
                render_citation_card(cit)


if __name__ == "__main__":
    main()
