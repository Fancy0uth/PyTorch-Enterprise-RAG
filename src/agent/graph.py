"""LangGraph Agentic RAG workflow: multi-hop decomposition, CRAG retry (max 2), safe refusal."""

from __future__ import annotations

import logging
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from src.agent.llm_client import ChatLLM, extract_json_object
from src.observability.langfuse_client import ObservabilityTracer
from src.retrieval.hybrid_retriever import (
    HybridRetriever,
    RetrievalOptions,
    RetrievedDoc,
    UserRole,
)

logger = logging.getLogger(__name__)

MAX_CRAG_RETRIES = 2
_VERSION_TOKEN_RE = re.compile(r"\b(v1\.13\.1|v2\.5\.1)\b", re.IGNORECASE)
_COMPARE_KEYWORDS = ("对比", "区别", "差异", "演进", "升级", "变化", "compare", "diff", "vs")


@dataclass(slots=True)
class SubQuery:
    """Single atomic query emitted by the decomposer or CRAG rewriter."""

    text: str
    target_version: str | None = None


@dataclass(slots=True)
class QueryRequest:
    """Runtime query parameters including RBAC identity and live ablation toggles."""

    question: str
    role: UserRole = "guest"
    doc_version: str | None = None
    enable_bm25: bool = True
    enable_reranker: bool = True
    enable_crag_loop: bool = True
    enable_cache: bool = True
    top_k_final: int = 5


@dataclass(slots=True)
class AgentResult:
    """Final structured output of a RAG execution."""

    question: str
    answer: str
    refused: bool
    role: UserRole
    doc_version: str | None
    citations: list[dict[str, Any]] = field(default_factory=list)
    sub_queries: list[str] = field(default_factory=list)
    retry_count: int = 0
    grade: str = "sufficient"
    grade_reason: str = ""
    degraded_flags: list[str] = field(default_factory=list)
    trace_steps: list[dict[str, Any]] = field(default_factory=list)
    cache_hit: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "answer": self.answer,
            "refused": self.refused,
            "role": self.role,
            "doc_version": self.doc_version,
            "citations": self.citations,
            "sub_queries": self.sub_queries,
            "retry_count": self.retry_count,
            "grade": self.grade,
            "grade_reason": self.grade_reason,
            "degraded_flags": self.degraded_flags,
            "trace_steps": self.trace_steps,
            "cache_hit": self.cache_hit,
        }


class RAGState(TypedDict, total=False):
    """Typed LangGraph state flowing across decompose -> retrieve -> grade -> rewrite/generate/refuse."""

    question: str
    role: UserRole
    doc_version: str | None
    enable_bm25: bool
    enable_reranker: bool
    enable_crag_loop: bool
    top_k_final: int

    sub_queries: list[SubQuery]
    retrieved_docs: list[RetrievedDoc]
    grade: Literal["sufficient", "insufficient"]
    grade_reason: str
    retry_count: int
    degraded_flags: list[str]
    trace_steps: list[dict[str, Any]]

    answer: str
    refused: bool
    citations: list[dict[str, Any]]


def _heuristic_decompose(question: str, forced_version: str | None) -> list[SubQuery]:
    """Deterministic fallback decomposition for cross-version comparisons."""
    if forced_version and forced_version.lower() not in {"all", "any", "*"}:
        return [SubQuery(text=question, target_version=forced_version)]

    versions_found = list(dict.fromkeys(m.lower() for m in _VERSION_TOKEN_RE.findall(question)))
    if len(versions_found) >= 2:
        return [SubQuery(text=f"{question} ({ver})", target_version=ver) for ver in versions_found[:2]]

    q_lower = question.lower()
    if any(kw in q_lower for kw in _COMPARE_KEYWORDS) and not versions_found:
        return [
            SubQuery(text=f"v1.13.1 {question}", target_version="v1.13.1"),
            SubQuery(text=f"v2.5.1 {question}", target_version="v2.5.1"),
        ]

    return [SubQuery(text=question, target_version=versions_found[0] if len(versions_found) == 1 else None)]


def _build_generation_messages(question: str, docs: list[RetrievedDoc]) -> list[dict[str, str]]:
    context_lines: list[str] = []
    for idx, doc in enumerate(docs, start=1):
        context_lines.append(
            f"[{idx}] file={doc.file_path} | version={doc.doc_version} | "
            f"access={doc.access_level} | section={doc.heading_path}\n"
            f"{doc.parent_text}"
        )
    context_str = "\n\n---\n\n".join(context_lines)
    system_prompt = (
        "你是 PyTorch-Enterprise-RAG 企业研发知识库专家助手。\n"
        "严格规则：\n"
        "1. 只能依据给定的参考资料作答，严禁编造未出现的内部规范、参数或版本行为。\n"
        "2. 每个关键结论后使用 [1]、[2] 等内联引用编号指向参考资料。\n"
        "3. 若涉及跨版本对比，请分别明确标注 v1.13.1 与 v2.5.1 的差异。\n"
        "4. 如果参考资料存在局部缺失，请如实指出。"
    )
    user_prompt = f"参考资料：\n{context_str}\n\n用户问题：{question}"
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


class RAGAgentEngine:
    """Compiles and executes the LangGraph Agentic RAG + CRAG state machine."""

    def __init__(
        self,
        *,
        retriever: HybridRetriever,
        llm: ChatLLM,
        tracer: ObservabilityTracer | None = None,
        max_retries: int = MAX_CRAG_RETRIES,
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.tracer = tracer
        self.max_retries = max_retries
        self._graph = self._build_graph()

    def _build_graph(self):
        graph = StateGraph(RAGState)
        graph.add_node("decompose", self._node_decompose)
        graph.add_node("retrieve", self._node_retrieve)
        graph.add_node("grade", self._node_grade)
        graph.add_node("rewrite", self._node_rewrite)
        graph.add_node("generate", self._node_generate)
        graph.add_node("refuse", self._node_refuse)

        graph.add_edge(START, "decompose")
        graph.add_edge("decompose", "retrieve")
        graph.add_edge("retrieve", "grade")
        graph.add_conditional_edges(
            "grade",
            self._route_after_grade,
            {
                "generate": "generate",
                "rewrite": "rewrite",
                "refuse": "refuse",
            },
        )
        graph.add_edge("rewrite", "retrieve")
        graph.add_edge("generate", END)
        graph.add_edge("refuse", END)
        return graph.compile()

    def _append_step(self, state: RAGState, node: str, detail: dict[str, Any]) -> list[dict[str, Any]]:
        steps = list(state.get("trace_steps", []))
        steps.append({"node": node, **detail})
        return steps

    def _node_decompose(self, state: RAGState) -> RAGState:
        question = state["question"]
        forced_version = state.get("doc_version")
        sub_queries = _heuristic_decompose(question, forced_version)

        # Let LLM split complex multi-hop questions while preserving forced version constraints
        if len(sub_queries) == 1 and len(question) >= 18:
            try:
                raw = self.llm.complete(
                    [
                        {
                            "role": "system",
                            "content": (
                                "将研发知识库问题拆解为 1 到 3 个最简检索子查询。"
                                '仅输出 JSON：{"sub_queries": [{"text": "...", "doc_version": null|"v1.13.1"|"v2.5.1"|"internal"}]}。'
                                "如果单跳问题无需拆解，只输出 1 条。"
                            ),
                        },
                        {"role": "user", "content": question},
                    ],
                    temperature=0.0,
                )
                parsed = extract_json_object(raw)
                items = parsed.get("sub_queries")
                if isinstance(items, list) and items:
                    built: list[SubQuery] = []
                    for item in items[:3]:
                        if isinstance(item, dict) and str(item.get("text", "")).strip():
                            ver = forced_version or item.get("doc_version")
                            # Guests may never escalate target_version to internal
                            if state["role"] != "employee" and ver == "internal":
                                ver = None
                            built.append(SubQuery(text=str(item["text"]).strip(), target_version=ver))
                        elif isinstance(item, str) and item.strip():
                            built.append(SubQuery(text=item.strip(), target_version=forced_version))
                    if built:
                        sub_queries = built
            except Exception as exc:
                logger.debug("LLM decompose fallback to heuristic: %s", exc)

        steps = self._append_step(
            state,
            "decompose",
            {"sub_queries": [{"text": sq.text, "version": sq.target_version} for sq in sub_queries]},
        )
        return {
            "sub_queries": sub_queries,
            "retry_count": 0,
            "degraded_flags": [],
            "trace_steps": steps,
        }

    def _node_retrieve(self, state: RAGState) -> RAGState:
        role = state["role"]
        forced_version = state.get("doc_version")
        sub_queries = state.get("sub_queries") or [SubQuery(text=state["question"], target_version=forced_version)]
        top_k_final = state.get("top_k_final", 5)

        merged: dict[str, RetrievedDoc] = {}
        per_query_docs: list[list[RetrievedDoc]] = []
        degraded = list(state.get("degraded_flags", []))
        per_query_hits: list[int] = []

        for sq in sub_queries:
            target_ver = forced_version if forced_version not in {None, "", "all"} else sq.target_version
            outcome = self.retriever.retrieve(
                sq.text,
                RetrievalOptions(
                    role=role,
                    doc_version=target_ver,
                    top_k_recall=max(20, top_k_final * 4),
                    top_k_final=top_k_final,
                    enable_bm25=state.get("enable_bm25", True),
                    enable_reranker=state.get("enable_reranker", True),
                ),
            )
            per_query_hits.append(len(outcome.docs))
            per_query_docs.append(outcome.docs)
            for flag in outcome.degraded_flags:
                if flag not in degraded:
                    degraded.append(flag)
            for doc in outcome.docs:
                existing = merged.get(doc.parent_id)
                if existing is None or doc.final_score > existing.final_score:
                    merged[doc.parent_id] = doc

        # Round-robin quota across sub-queries prevents one version from crowding out another
        ranked: list[RetrievedDoc] = []
        selected_ids: set[str] = set()
        if len(per_query_docs) > 1:
            max_len = max((len(lst) for lst in per_query_docs), default=0)
            for idx in range(max_len):
                for lst in per_query_docs:
                    if idx < len(lst):
                        doc = lst[idx]
                        if doc.parent_id not in selected_ids:
                            ranked.append(merged[doc.parent_id])
                            selected_ids.add(doc.parent_id)
                            if len(ranked) >= top_k_final:
                                break
                if len(ranked) >= top_k_final:
                    break
        else:
            ranked = sorted(merged.values(), key=lambda d: d.final_score, reverse=True)[:top_k_final]
        steps = self._append_step(
            state,
            "retrieve",
            {
                "retry_count": state.get("retry_count", 0),
                "queries": [sq.text for sq in sub_queries],
                "per_query_hits": per_query_hits,
                "merged_count": len(ranked),
                "degraded_flags": degraded,
            },
        )
        return {
            "retrieved_docs": ranked,
            "degraded_flags": degraded,
            "trace_steps": steps,
        }

    def _node_grade(self, state: RAGState) -> RAGState:
        docs = state.get("retrieved_docs", [])
        if not docs:
            grade: Literal["sufficient", "insufficient"] = "insufficient"
            reason = "未检索到满足当前权限与版本条件的相关文档。"
        elif not state.get("enable_crag_loop", True):
            grade = "sufficient"
            reason = "CRAG 循环开关已关闭，直接进入生成阶段。"
        else:
            grade, reason = self._llm_grade_evidence(state["question"], docs)

        steps = self._append_step(
            state,
            "grade",
            {"grade": grade, "reason": reason, "retry_count": state.get("retry_count", 0)},
        )
        return {
            "grade": grade,
            "grade_reason": reason,
            "trace_steps": steps,
        }

    def _llm_grade_evidence(
        self,
        question: str,
        docs: list[RetrievedDoc],
    ) -> tuple[Literal["sufficient", "insufficient"], str]:
        snips = "\n\n".join(
            f"[{i}] (version={d.doc_version} | file={d.file_path} | section={d.heading_path})\n"
            f"{d.parent_text[:1800]}"
            for i, d in enumerate(docs[:5], start=1)
        )
        try:
            raw = self.llm.complete(
                [
                    {
                        "role": "system",
                        "content": (
                            "你是严格的 CRAG 证据充分性裁判。判断给定的父块证据是否足以有依据地回答用户问题。\n"
                            "判定原则：\n"
                            "1. 若证据包含回答问题的核心参数、规则或事实（对于跨版本对比，只要已召回两个版本各自的相关文档片段可供综合对比即可，无需文档自带现成对比表），判定为 sufficient。\n"
                            "2. 若证据与问题核心实体无关（例如问到了文档中完全不存在的虚构 API/概念），或核心数值/结论完全缺失，判定为 insufficient。\n"
                            '仅输出 JSON：{"grade": "sufficient" | "insufficient", "reason": "简短中文理由"}'
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"问题：{question}\n\n检索父块证据：\n{snips}",
                    },
                ],
                temperature=0.0,
            )
            parsed = extract_json_object(raw)
            verdict = str(parsed.get("grade", "")).strip().lower()
            reason = str(parsed.get("reason", "")).strip() or "LLM 相关性评估完成"
            if verdict in {"sufficient", "insufficient"}:
                return verdict, reason  # type: ignore[return-value]
        except Exception as exc:
            logger.warning("CRAG grader failed, defaulting to score heuristic: %s", exc)

        # Conservative score-based fallback if LLM grader fails to return valid JSON
        top_score = docs[0].final_score
        if top_score >= 0.25:
            return "sufficient", f"降级按最高相关性得分({top_score:.3f})放行"
        return "insufficient", f"降级判定最高相关性得分({top_score:.3f})过低"

    def _route_after_grade(self, state: RAGState) -> Literal["generate", "rewrite", "refuse"]:
        if state.get("grade") == "sufficient":
            return "generate"
        if not state.get("enable_crag_loop", True):
            return "refuse"
        if state.get("retry_count", 0) < self.max_retries:
            return "rewrite"
        return "refuse"

    def _node_rewrite(self, state: RAGState) -> RAGState:
        next_retry = state.get("retry_count", 0) + 1
        question = state["question"]
        prev_queries = [sq.text for sq in state.get("sub_queries", [])]
        reason = state.get("grade_reason", "")
        forced_version = state.get("doc_version")

        rewritten_text = f"{question} 关键术语 参数 规范"
        try:
            raw = self.llm.complete(
                [
                    {
                        "role": "system",
                        "content": (
                            "你是查询改写专家。前一次检索未命中足够证据，请换用更精准的 PyTorch API 符号、"
                            "类名、报错关键词或内部规范术语改写检索查询。仅输出改写后的单行查询文本。"
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"原问题：{question}\n已尝试查询：{prev_queries}\n不足原因：{reason}",
                    },
                ],
                temperature=0.2,
            )
            if raw.strip():
                rewritten_text = raw.strip().splitlines()[0]
        except Exception as exc:
            logger.warning("CRAG rewrite LLM failed, using fallback rewrite: %s", exc)

        prev_sub_queries = state.get("sub_queries", [])
        distinct_versions = list(
            dict.fromkeys(sq.target_version for sq in prev_sub_queries if sq.target_version)
        )
        if len(distinct_versions) >= 2 and not forced_version:
            new_sub_queries = [
                SubQuery(text=f"{rewritten_text} ({ver})", target_version=ver)
                for ver in distinct_versions[:2]
            ]
        else:
            new_sub_queries = [SubQuery(text=rewritten_text, target_version=forced_version)]
        steps = self._append_step(
            state,
            "rewrite",
            {"retry_count": next_retry, "rewritten_query": rewritten_text},
        )
        return {
            "sub_queries": new_sub_queries,
            "retry_count": next_retry,
            "trace_steps": steps,
        }

    def _node_generate(self, state: RAGState) -> RAGState:
        docs = state.get("retrieved_docs", [])
        messages = _build_generation_messages(state["question"], docs)
        answer = self.llm.complete(messages, temperature=0.1)
        citations = [doc.to_citation_dict(rank=i) for i, doc in enumerate(docs, start=1)]
        steps = self._append_step(
            state,
            "generate",
            {"citation_count": len(citations)},
        )
        return {
            "answer": answer,
            "refused": False,
            "citations": citations,
            "trace_steps": steps,
        }

    def _node_refuse(self, state: RAGState) -> RAGState:
        role = state["role"]
        retries = state.get("retry_count", 0)
        reason = state.get("grade_reason", "证据不足")
        if role == "guest":
            answer = (
                "抱歉，在当前公开文档权限（guest）范围内，经过多次检索仍未找到足以回答该问题的可靠依据。"
                "如果该问题涉及企业内部训练平台规范或排障手册，请切换至授权员工（employee）身份后重试。"
            )
        else:
            answer = (
                f"抱歉，在知识库中经过 {retries} 轮改写检索后仍未找到足够可靠的依据（原因：{reason}）。"
                "为防止幻觉与误导，我无法给出确定回答，建议核实具体版本号、API 名称或补充相关文档。"
            )
        steps = self._append_step(
            state,
            "refuse",
            {"retry_count": retries, "reason": reason},
        )
        return {
            "answer": answer,
            "refused": True,
            "citations": [],
            "trace_steps": steps,
        }

    def run(self, request: QueryRequest) -> AgentResult:
        """Execute full LangGraph workflow synchronously and return AgentResult."""
        initial_state: RAGState = {
            "question": request.question,
            "role": request.role,
            "doc_version": request.doc_version,
            "enable_bm25": request.enable_bm25,
            "enable_reranker": request.enable_reranker,
            "enable_crag_loop": request.enable_crag_loop,
            "top_k_final": request.top_k_final,
        }

        if self.tracer is not None:
            with self.tracer.trace_span(
                "rag_agent_run",
                metadata={"role": request.role, "doc_version": request.doc_version},
            ):
                final_state = self._graph.invoke(initial_state)
                self.tracer.flush()
        else:
            final_state = self._graph.invoke(initial_state)

        return AgentResult(
            question=request.question,
            answer=final_state.get("answer", ""),
            refused=bool(final_state.get("refused", False)),
            role=request.role,
            doc_version=request.doc_version,
            citations=list(final_state.get("citations", [])),
            sub_queries=[sq.text for sq in final_state.get("sub_queries", [])],
            retry_count=int(final_state.get("retry_count", 0)),
            grade=str(final_state.get("grade", "sufficient")),
            grade_reason=str(final_state.get("grade_reason", "")),
            degraded_flags=list(final_state.get("degraded_flags", [])),
            trace_steps=list(final_state.get("trace_steps", [])),
        )

    def stream_events(self, request: QueryRequest) -> Iterator[dict[str, Any]]:
        """Run retrieval/CRAG nodes then stream LLM answer tokens for SSE endpoints."""
        state: RAGState = {
            "question": request.question,
            "role": request.role,
            "doc_version": request.doc_version,
            "enable_bm25": request.enable_bm25,
            "enable_reranker": request.enable_reranker,
            "enable_crag_loop": request.enable_crag_loop,
            "top_k_final": request.top_k_final,
        }

        state.update(self._node_decompose(state))
        yield {"event": "step", "data": state["trace_steps"][-1]}

        while True:
            state.update(self._node_retrieve(state))
            yield {"event": "step", "data": state["trace_steps"][-1]}

            state.update(self._node_grade(state))
            yield {"event": "step", "data": state["trace_steps"][-1]}

            route = self._route_after_grade(state)
            if route == "rewrite":
                state.update(self._node_rewrite(state))
                yield {"event": "step", "data": state["trace_steps"][-1]}
                continue
            break

        if route == "refuse":
            state.update(self._node_refuse(state))
            yield {"event": "step", "data": state["trace_steps"][-1]}
            yield {"event": "citations", "data": []}
            yield {"event": "token", "data": state["answer"]}
            result = AgentResult(
                question=request.question,
                answer=state["answer"],
                refused=True,
                role=request.role,
                doc_version=request.doc_version,
                citations=[],
                sub_queries=[sq.text for sq in state.get("sub_queries", [])],
                retry_count=int(state.get("retry_count", 0)),
                grade=str(state.get("grade", "insufficient")),
                grade_reason=str(state.get("grade_reason", "")),
                degraded_flags=list(state.get("degraded_flags", [])),
                trace_steps=list(state.get("trace_steps", [])),
            )
            yield {"event": "done", "data": result.to_dict()}
            return

        docs = state.get("retrieved_docs", [])
        citations = [doc.to_citation_dict(rank=i) for i, doc in enumerate(docs, start=1)]
        yield {"event": "citations", "data": citations}

        messages = _build_generation_messages(request.question, docs)
        chunks: list[str] = []
        for token in self.llm.stream(messages, temperature=0.1):
            chunks.append(token)
            yield {"event": "token", "data": token}

        answer = "".join(chunks).strip()
        state["trace_steps"] = self._append_step(
            state,
            "generate",
            {"citation_count": len(citations)},
        )
        result = AgentResult(
            question=request.question,
            answer=answer,
            refused=False,
            role=request.role,
            doc_version=request.doc_version,
            citations=citations,
            sub_queries=[sq.text for sq in state.get("sub_queries", [])],
            retry_count=int(state.get("retry_count", 0)),
            grade=str(state.get("grade", "sufficient")),
            grade_reason=str(state.get("grade_reason", "")),
            degraded_flags=list(state.get("degraded_flags", [])),
            trace_steps=list(state.get("trace_steps", [])),
        )
        yield {"event": "done", "data": result.to_dict()}
