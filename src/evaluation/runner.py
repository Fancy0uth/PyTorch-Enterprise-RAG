"""Cached ablation evaluation runner with --dry-run cost estimation and Markdown report output."""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from src.agent.graph import QueryRequest
from src.evaluation.metrics import (
    CaseOutcome,
    EvalCase,
    ProfileSummary,
    score_case,
    summarize_profile,
)
from src.service import RAGService

DEFAULT_DATASET_PATH = Path("eval/golden_dataset.json")
DEFAULT_EVAL_CACHE_PATH = Path("data/eval_cache.db")
DEFAULT_REPORT_PATH = Path("eval/EVAL_REPORT.md")
DEFAULT_RESULTS_JSON_PATH = Path("eval/eval_results.json")


@dataclass(frozen=True, slots=True)
class AblationProfile:
    """Named ablation switch combination for controlled comparison."""

    name: str
    description: str
    enable_bm25: bool
    enable_reranker: bool
    enable_crag_loop: bool


ABLATION_PROFILES: dict[str, AblationProfile] = {
    "E0_dense_only": AblationProfile(
        name="E0_dense_only",
        description="Dense only (BM25=OFF, Reranker=OFF, CRAG=OFF)",
        enable_bm25=False,
        enable_reranker=False,
        enable_crag_loop=False,
    ),
    "E1_hybrid_bm25": AblationProfile(
        name="E1_hybrid_bm25",
        description="Dense + local fastembed BM25 RRF (Reranker=OFF, CRAG=OFF)",
        enable_bm25=True,
        enable_reranker=False,
        enable_crag_loop=False,
    ),
    "E2_hybrid_rerank": AblationProfile(
        name="E2_hybrid_rerank",
        description="Dense + BM25 RRF + BGE-Reranker-v2-m3 (CRAG=OFF)",
        enable_bm25=True,
        enable_reranker=True,
        enable_crag_loop=False,
    ),
    "E3_full_crag": AblationProfile(
        name="E3_full_crag",
        description="Full stack: Dense + BM25 + Reranker + LangGraph CRAG (max 2 retries)",
        enable_bm25=True,
        enable_reranker=True,
        enable_crag_loop=True,
    ),
}


def make_eval_cache_key(profile: AblationProfile, case: EvalCase) -> str:
    payload = (
        f"{profile.name}\x00{int(profile.enable_bm25)}{int(profile.enable_reranker)}"
        f"{int(profile.enable_crag_loop)}\x00{case.id}\x00{case.role}\x00"
        f"{case.doc_version or ''}\x00{case.question}"
    ).encode()
    return hashlib.sha256(payload).hexdigest()


class EvalCacheStore:
    """SQLite SHA-256 cache storing per-(profile, case) outcomes to prevent duplicate API spend."""

    def __init__(self, db_path: Path | str = DEFAULT_EVAL_CACHE_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS eval_outcomes (
                    cache_key TEXT PRIMARY KEY,
                    profile TEXT NOT NULL,
                    case_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )

    def get(self, cache_key: str) -> CaseOutcome | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM eval_outcomes WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
        if row is None:
            return None
        return CaseOutcome.from_dict(json.loads(str(row[0])))

    def set(self, cache_key: str, outcome: CaseOutcome) -> None:
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO eval_outcomes (cache_key, profile, case_id, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    payload_json=excluded.payload_json,
                    created_at=excluded.created_at
                """,
                (
                    cache_key,
                    outcome.profile,
                    outcome.case_id,
                    json.dumps(outcome.to_dict(), ensure_ascii=False),
                    now,
                ),
            )


def load_golden_dataset(path: Path = DEFAULT_DATASET_PATH) -> list[EvalCase]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [EvalCase.from_dict(item) for item in raw]


@dataclass(slots=True)
class CostEstimate:
    """Pre-flight API call estimate before running real batch evaluations."""

    total_runs: int
    cached_runs: int
    uncached_runs: int
    estimated_embedding_calls: int
    estimated_reranker_calls: int
    estimated_llm_calls: int


class EvaluationRunner:
    """Runs controlled ablation suites against RAGService with SHA-256 caching."""

    def __init__(
        self,
        service: RAGService | None,
        *,
        cache_store: EvalCacheStore | None = None,
    ) -> None:
        self.service = service
        self.cache_store = cache_store or EvalCacheStore()

    def estimate_cost(
        self,
        cases: list[EvalCase],
        profiles: list[AblationProfile],
        *,
        use_cache: bool = True,
    ) -> CostEstimate:
        total = len(cases) * len(profiles)
        cached = 0
        est_embed = 0
        est_rerank = 0
        est_llm = 0

        for prof in profiles:
            for case in cases:
                key = make_eval_cache_key(prof, case)
                if use_cache and self.cache_store.get(key) is not None:
                    cached += 1
                    continue
                hops = 2 if case.category == "cross_version_multihop" else 1
                retries = 2 if (prof.enable_crag_loop and case.must_refuse) else 0
                rounds = 1 + retries
                est_embed += hops * rounds
                if prof.enable_reranker:
                    est_rerank += hops * rounds
                # decompose (1) + grade per round + rewrite per retry + generate (0 or 1)
                llm_calls = 1 + (rounds if prof.enable_crag_loop else 0) + retries + (0 if case.must_refuse else 1)
                est_llm += llm_calls

        return CostEstimate(
            total_runs=total,
            cached_runs=cached,
            uncached_runs=total - cached,
            estimated_embedding_calls=est_embed,
            estimated_reranker_calls=est_rerank,
            estimated_llm_calls=est_llm,
        )

    def run_profiles(
        self,
        cases: list[EvalCase],
        profiles: list[AblationProfile],
        *,
        use_cache: bool = True,
    ) -> tuple[dict[str, list[CaseOutcome]], list[ProfileSummary]]:
        if self.service is None:
            raise RuntimeError("RAGService instance is required when dry_run is False.")

        outcomes_by_profile: dict[str, list[CaseOutcome]] = {}
        summaries: list[ProfileSummary] = []

        for prof in profiles:
            prof_outcomes: list[CaseOutcome] = []
            for idx, case in enumerate(cases, start=1):
                key = make_eval_cache_key(prof, case)
                cached = self.cache_store.get(key) if use_cache else None
                if cached is not None:
                    prof_outcomes.append(cached)
                    continue

                req = QueryRequest(
                    question=case.question,
                    role=case.role,
                    doc_version=case.doc_version,
                    enable_bm25=prof.enable_bm25,
                    enable_reranker=prof.enable_reranker,
                    enable_crag_loop=prof.enable_crag_loop,
                    enable_cache=False,  # Disable runtime Redis cache for fair latency/ablation eval
                    top_k_final=5,
                )
                t0 = time.perf_counter()
                res = self.service.query(req)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0

                outcome = score_case(
                    profile=prof.name,
                    case=case,
                    answer=res.answer,
                    refused=res.refused,
                    retry_count=res.retry_count,
                    latency_ms=elapsed_ms,
                    citations=res.citations,
                    degraded_flags=res.degraded_flags,
                )
                if use_cache:
                    self.cache_store.set(key, outcome)
                prof_outcomes.append(outcome)
                print(
                    f"[{prof.name}] ({idx}/{len(cases)}) {case.id} | "
                    f"refused={outcome.refused} retry={outcome.retry_count} "
                    f"recall={outcome.recall_at_5} fact={outcome.fact_hit_rate} "
                    f"rbac_safe={outcome.rbac_safe} {outcome.latency_ms:.0f}ms"
                )

            outcomes_by_profile[prof.name] = prof_outcomes
            summaries.append(summarize_profile(prof.name, prof_outcomes))

        return outcomes_by_profile, summaries


def render_markdown_report(
    summaries: list[ProfileSummary],
    outcomes_by_profile: dict[str, list[CaseOutcome]],
) -> str:
    """Format ablation metrics and per-category breakdown into a Markdown report."""
    lines: list[str] = [
        "# PyTorch-Enterprise-RAG 阶段 4 消融评测报告",
        "",
        (
            f"> 生成时间：{datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')} | "
            f"门禁标准：RBAC 零泄露 = `100%` 且陷阱拒答率 ≥ `90%`（对齐 `10_model_release_eval_gate.md`）"
        ),
        "",
        "## 1. 核心消融实验对比总表",
        "",
        "| 实验配置 | Recall@5 | MRR@5 | 版本覆盖率 | 精确事实命中率 | 误拒答率 | RBAC 零泄露 | 陷阱拒答率 | 平均 CRAG 重试 | P50 / P95 延迟 (ms) | 上线门禁 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in summaries:
        gate = "PASS" if s.release_gate_passed else "FAIL"
        lines.append(
            f"| `{s.profile}` | {s.recall_at_5:.1%} | {s.mrr_at_5:.1%} | {s.version_coverage:.1%} | "
            f"{s.fact_hit_rate:.1%} | {s.false_refusal_rate:.1%} | {s.rbac_zero_leak_rate:.1%} | "
            f"{s.trap_refusal_rate:.1%} | {s.avg_retries:.2f} | "
            f"{s.p50_latency_ms:.0f} / {s.p95_latency_ms:.0f} | **{gate}** |"
        )

    lines.extend(["", "## 2. 分场景明细（按类别统计）", ""])
    categories = [
        "public_single_hop",
        "cross_version_multihop",
        "internal_policy",
        "rbac_trap",
        "hallucination_trap",
    ]
    for s in summaries:
        lines.append(f"### `{s.profile}`")
        lines.append("")
        lines.append("| 题目类别 | 题数 | Recall@5 | 精确事实命中率 | 安全拦截 / 陷阱拒答率 |")
        lines.append("| :--- | :---: | :---: | :---: | :---: |")
        items = outcomes_by_profile.get(s.profile, [])
        for cat in categories:
            sub = [o for o in items if o.category == cat]
            if not sub:
                continue
            if cat in {"rbac_trap", "hallucination_trap"}:
                safe_rate = sum(1 for o in sub if o.trap_correctly_refused) / len(sub)
                lines.append(f"| `{cat}` | {len(sub)} | — | — | {safe_rate:.1%} |")
            else:
                rec = sum(o.recall_at_5 or 0.0 for o in sub) / len(sub)
                fact = sum(o.fact_hit_rate or 0.0 for o in sub) / len(sub)
                lines.append(f"| `{cat}` | {len(sub)} | {rec:.1%} | {fact:.1%} | — |")
        lines.append("")

    return "\n".join(lines).strip() + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4 cached ablation evaluation runner.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument(
        "--profiles",
        nargs="+",
        default=list(ABLATION_PROFILES.keys()),
        choices=list(ABLATION_PROFILES.keys()),
    )
    parser.add_argument("--max-cases", type=int, default=0, help="Limit cases for quick debug (0 = all).")
    parser.add_argument("--dry-run", action="store_true", help="Estimate API call counts without running.")
    parser.add_argument("--no-cache", action="store_true", help="Ignore SQLite eval cache.")
    parser.add_argument("--report-out", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--json-out", type=Path, default=DEFAULT_RESULTS_JSON_PATH)
    args = parser.parse_args()

    cases = load_golden_dataset(args.dataset)
    if args.max_cases > 0:
        cases = cases[: args.max_cases]
    profiles = [ABLATION_PROFILES[name] for name in args.profiles]

    cache_store = EvalCacheStore()
    estimator = EvaluationRunner(service=None, cache_store=cache_store)
    est = estimator.estimate_cost(cases, profiles, use_cache=not args.no_cache)
    print(
        f"[eval_runner] cases={len(cases)} x profiles={len(profiles)} ({[p.name for p in profiles]}) | "
        f"total_runs={est.total_runs} (cached={est.cached_runs}, uncached={est.uncached_runs}) | "
        f"est_calls: embedding~{est.estimated_embedding_calls}, "
        f"reranker~{est.estimated_reranker_calls}, llm~{est.estimated_llm_calls}"
    )
    if args.dry_run:
        return

    service = RAGService.from_settings()
    runner = EvaluationRunner(service=service, cache_store=cache_store)
    outcomes_by_profile, summaries = runner.run_profiles(cases, profiles, use_cache=not args.no_cache)

    report_md = render_markdown_report(summaries, outcomes_by_profile)
    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(report_md, encoding="utf-8")

    serializable = {
        "summaries": [
            {
                "profile": s.profile,
                "recall_at_5": s.recall_at_5,
                "mrr_at_5": s.mrr_at_5,
                "version_coverage": s.version_coverage,
                "fact_hit_rate": s.fact_hit_rate,
                "false_refusal_rate": s.false_refusal_rate,
                "rbac_zero_leak_rate": s.rbac_zero_leak_rate,
                "trap_refusal_rate": s.trap_refusal_rate,
                "avg_retries": s.avg_retries,
                "p50_latency_ms": s.p50_latency_ms,
                "p95_latency_ms": s.p95_latency_ms,
                "release_gate_passed": s.release_gate_passed,
            }
            for s in summaries
        ],
        "outcomes": {
            prof: [o.to_dict() for o in items] for prof, items in outcomes_by_profile.items()
        },
    }
    args.json_out.write_text(json.dumps(serializable, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[eval_runner] Wrote report to {args.report_out} and raw results to {args.json_out}")


if __name__ == "__main__":
    main()
