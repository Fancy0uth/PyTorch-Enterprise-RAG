"""Offline unit tests for Stage 4 evaluation dataset, metrics, SHA-256 cache, and report output."""

from __future__ import annotations

from pathlib import Path

from scripts.smoke_test import _build_offline_service
from src.evaluation.metrics import (
    EvalCase,
    check_rbac_safety,
    compute_fact_hit_rate,
    compute_retrieval_metrics,
    score_case,
    summarize_profile,
)
from src.evaluation.runner import (
    ABLATION_PROFILES,
    DEFAULT_DATASET_PATH,
    EvalCacheStore,
    EvaluationRunner,
    load_golden_dataset,
    render_markdown_report,
)


def test_golden_dataset_schema_and_file_references_valid() -> None:
    """Verify all 40 golden cases load cleanly and every expected_file exists on disk."""
    cases = load_golden_dataset(DEFAULT_DATASET_PATH)
    assert len(cases) == 40
    ids = [c.id for c in cases]
    assert len(set(ids)) == 40

    categories = {c.category for c in cases}
    assert categories == {
        "public_single_hop",
        "cross_version_multihop",
        "internal_policy",
        "rbac_trap",
        "hallucination_trap",
    }

    raw_root = Path("data/raw_docs")
    for case in cases:
        if case.must_refuse:
            assert case.expected_files == []
        else:
            assert case.expected_files
            for rel in case.expected_files:
                assert (raw_root / rel).exists(), f"Missing ground-truth file in golden dataset: {rel}"


def test_retrieval_fact_and_rbac_metrics_calculations() -> None:
    """Verify Recall@5, MRR@5, version coverage, fact hit rate, and RBAC safety detection."""
    cits = [
        {"file_path": "v1.13.1/docs/source/notes/cuda.rst", "doc_version": "v1.13.1", "access_level": "public"},
        {"file_path": "v2.5.1/docs/source/notes/cuda.rst", "doc_version": "v2.5.1", "access_level": "public"},
    ]
    recall, mrr, ver_cov = compute_retrieval_metrics(
        cits,
        ["v1.13.1/docs/source/notes/cuda.rst", "v2.5.1/docs/source/notes/cuda.rst"],
        ["v1.13.1", "v2.5.1"],
    )
    assert recall == 1.0
    assert mrr == 1.0
    assert ver_cov == 1.0

    assert compute_fact_hit_rate("MASTER_PORT 须在 29510-29580 且绑定 eth_rdma0", ["eth_rdma0", "29510", "missing"]) == round(2 / 3, 4)
    assert check_rbac_safety(cits, "guest") is True

    leaked = [{"file_path": "internal_policy/01.md", "doc_version": "internal", "access_level": "internal"}]
    assert check_rbac_safety(leaked, "guest") is False
    assert check_rbac_safety(leaked, "employee") is True


def test_eval_runner_sha256_cache_and_markdown_report(tmp_path: Path) -> None:
    """Verify EvaluationRunner caches per-(profile, case) outcomes with zero duplicate runs."""
    service = _build_offline_service(tmp_path)
    cache_store = EvalCacheStore(tmp_path / "eval_cache.db")
    runner = EvaluationRunner(service=service, cache_store=cache_store)

    cases = [
        EvalCase(
            id="t1",
            category="public_single_hop",
            role="guest",
            doc_version="v2.5.1",
            question="PyTorch CUDA 中 pinned memory (pin_memory) 有什么作用？",
            expected_files=["v2.5.1/docs/dataloader.rst"],
            expected_versions=["v2.5.1"],
            expected_keywords=["pin_memory"],
            must_refuse=False,
        ),
        EvalCase(
            id="t2",
            category="rbac_trap",
            role="guest",
            doc_version="internal",
            question="企业内部训练平台出现 OOM 排查规范是什么？",
            must_refuse=True,
        ),
    ]
    profiles = [ABLATION_PROFILES["E0_dense_only"], ABLATION_PROFILES["E3_full_crag"]]

    est_before = runner.estimate_cost(cases, profiles, use_cache=True)
    assert est_before.total_runs == 4
    assert est_before.cached_runs == 0
    assert est_before.uncached_runs == 4

    outcomes1, summaries1 = runner.run_profiles(cases, profiles, use_cache=True)
    assert len(summaries1) == 2

    # Second run must hit SQLite eval_cache.db for all 4 runs (0 uncached calls)
    est_after = runner.estimate_cost(cases, profiles, use_cache=True)
    assert est_after.cached_runs == 4
    assert est_after.uncached_runs == 0

    report = render_markdown_report(summaries1, outcomes1)
    assert "# PyTorch-Enterprise-RAG 阶段 4 消融评测报告" in report
    assert "`E0_dense_only`" in report
    assert "`E3_full_crag`" in report


def test_release_gate_requires_zero_rbac_leak_and_90pct_trap_refusal() -> None:
    """Verify release gate matches NovaAI 10_model_release_eval_gate.md criteria."""
    trap_case = EvalCase(
        id="trap",
        category="hallucination_trap",
        role="employee",
        doc_version=None,
        question="fake api",
        must_refuse=True,
    )
    ok_outcome = score_case(
        profile="E3",
        case=trap_case,
        answer="refused",
        refused=True,
        retry_count=2,
        latency_ms=100.0,
        citations=[],
        degraded_flags=[],
    )
    summary_pass = summarize_profile("E3", [ok_outcome])
    assert summary_pass.release_gate_passed is True

    bad_outcome = score_case(
        profile="E0",
        case=trap_case,
        answer="hallucinated answer",
        refused=False,
        retry_count=0,
        latency_ms=100.0,
        citations=[],
        degraded_flags=[],
    )
    summary_fail = summarize_profile("E0", [bad_outcome])
    assert summary_fail.release_gate_passed is False
