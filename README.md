# PyTorch-Enterprise-RAG

> 面向企业级研发知识库的多版本源码与内部规范 **Agentic RAG** 系统：融合 **多格式结构感知解析（`.rst`/`.md`/`.py` AST）**、**Parent-Child 父子溯源**、**RBAC 纵深权限隔离**、**Qdrant RRF 混合检索（在线 Dense + 本地 CPU BM25）**、**跨编码器精排**、**LangGraph CRAG 自反思拒答闭环**、**权限隔离两级 Redis 语义缓存** 与 **全链路可观测/优雅降级**。

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Qdrant](https://img.shields.io/badge/VectorDB-Qdrant_Hybrid-red)
![LangGraph](https://img.shields.io/badge/Agent-LangGraph_CRAG-green)
![FastAPI](https://img.shields.io/badge/API-FastAPI_SSE-teal)
![FastMCP](https://img.shields.io/badge/Protocol-FastMCP-purple)
![Tests](https://img.shields.io/badge/Offline_Tests-29_Passed-brightgreen)

---

## 1. 解决的企业级痛点

相比仅做“固定字数切分 + 纯向量召回 + 拼 Prompt”的演示型 RAG，本系统针对企业研发知识库落地中的 5 个核心痛点给出端到端工程方案：

| 企业痛点 | 本项目工程解法 |
| :--- | :--- |
| **代码块与参数表格被拦腰截断** | `.rst` / `.md` 按标题栈解析并把代码块与表格标为不可拆分的 `AtomicBlock`；`.py` 基于标准库 `ast` 按类/函数边界切分；采用 **Parent (~1024 tok) + Child (~256 tok)** 双层分块，小块精准召回、大块完整回溯 |
| **内部规范越权泄露** | **纵深 RBAC 防御**：Qdrant Payload 前置过滤（`guest` 锁死 `access_level="public"`）+ 检索器二次校验 + Redis 缓存按 `role + doc_version + 消融开关` 命名空间强隔离 |
| **跨版本 API 混答与精确符号漏检** | 独立管理 PyTorch `v1.13.1` / `v2.5.1` 与 `internal` 版本元数据；结合在线 `BAAI/bge-m3` 语义向量 + 本地 CPU `fastembed` BM25 稀疏向量做 Qdrant 原生 **RRF** 融合 + `BAAI/bge-reranker-v2-m3` 精排 |
| **召回不足时强行编造幻觉** | 基于 **LangGraph** 构建 `decompose → retrieve → grade → rewrite(最多2轮) → generate / refuse` CRAG 状态机，连续两轮证据不足自动安全拒答 |
| **重建索引与重复评测重复烧 Token** | 文件级 **SHA-256 增量同步**（未变跳过、改删先清旧再写新）；Contextual 前缀与阶段 4 评测均内置本地 SQLite **SHA-256 持久化缓存**与 `--dry-run` 调用量预估 |

---

## 2. 系统架构

```mermaid
flowchart LR
    subgraph Offline["离线增量索引管道 (Stage 1)"]
        RAW["raw_docs/<br/>v1.13.1 | v2.5.1 | internal_policy"] --> DIFF["SHA-256 增量对比<br/>sync_manifest.db"]
        DIFF --> PARSE["结构感知解析<br/>.rst / .md / .py(AST)"]
        PARSE --> PC["Parent-Child 分块<br/>代码块/表格零截断"]
        PC --> PSQL[("SQLite ParentStore")]
        PC --> CTX["Contextual 前缀缓存<br/>contextual_cache.db"]
        CTX --> ENC["Dense (bge-m3 HTTP)<br/>+ Sparse (fastembed BM25)"]
        ENC --> QD[("Qdrant Hybrid Collection<br/>Named Vectors + Keyword Index")]
    end

    subgraph Online["在线 Agentic RAG 引擎 (Stage 2 & 3)"]
        REQ["请求: question + role(guest/employee)<br/>+ doc_version + 实时消融开关"] --> CACHE["Redis 两级缓存<br/>Tier-1 精确(<20ms) / Tier-2 语义(>=0.86)"]
        CACHE -- "MISS" --> LG["LangGraph 状态机<br/>decompose -> retrieve -> grade"]
        LG --> RET["RBAC 前置过滤 + Qdrant RRF<br/>-> ParentStore 回溯 -> BGE Reranker"]
        RET --> LG
        LG -- "insufficient (retry < 2)" --> RW["CRAG 查询改写<br/>保真跨版本双跳"] --> LG
        LG -- "sufficient" --> GEN["带 [1][2] 溯源生成"]
        LG -- "retry >= 2" --> REF["安全拒答 (防幻觉/防越权)"]
    end

    subgraph Interfaces["企业级交付接口 (Stage 3)"]
        GEN & REF & CACHE --> API["FastAPI REST & SSE 流式接口"]
        GEN & REF & CACHE --> MCP["FastMCP 工具服务端 (3 Tools)"]
        GEN & REF & CACHE --> UI["Streamlit 实时消融 & 父子高亮工作台"]
    end
```

> 更详尽的数据流拆解与逐文件职责地图见 [ARCHITECTURE_WALKTHROUGH.md](ARCHITECTURE_WALKTHROUGH.md)。

---

## 3. 真机实测亮点数据

基于真实 PyTorch 双版本文档（`v1.13.1`、`v2.5.1`）与 10 篇 NovaAI 内部训练平台规范（含精确端口、工单号、镜像矩阵与排障阈值），对接 DeepSeek + 硅基流动 `BAAI/bge-m3` / `BAAI/bge-reranker-v2-m3` + 本地 Qdrant / Redis 的实测结果：

### 3.1 两级短路语义缓存延迟对比（同一 OOM 规范问题）

| 查询层级 | 命中状态 | 实测端到端耗时 | 相比冷查询提速 | 外部模型 API 调用 |
| :--- | :---: | :---: | :---: | :--- |
| **冷查询**（完整混合检索 + 精排 + CRAG + LLM） | `MISS` | `13,293.0 ms` | `1x`（基线） | Embedding + Reranker + LLM |
| **二级语义缓存**（换不同中文问法，余弦 `>= 0.86`） | **`HIT`** | **`1,197.2 ms`** | **~11x** | 仅 1 次 Embedding |
| **一级精确缓存**（归一化同问，零 Embedding 短路） | **`HIT`** | **`7.20 ms`** | **~1,846x** | **0 次（纯本地 Redis）** |

### 3.2 BM25 + Reranker 消融对比（含精确符号 `INFRA-SHM-EXT`、`XID 48`）

| 消融配置 | CRAG 重试轮数 | Top-3 召回排序表现 |
| :--- | :---: | :--- |
| **纯 Dense**（关闭 BM25 与 Reranker） | `2 / 2` | `[2][3]` 混入无关文档，目标规范 `02_dataloader_shm_policy.md` 被挤至 `[4][5]` |
| **Hybrid BM25 + BGE Reranker** | **`0 / 2`** | `02_dataloader_shm_policy.md`（Rerank `0.8845`）与 `03_oom_escalation_runbook.md`（RRF `1.0`, Rerank `0.9349`）跃升 **`[1][2]`**，首轮一次过审 |

### 3.3 5 场景全链路真实冒烟（`scripts/smoke_test.py`）
- **公开单跳查询（`guest`）**：`PASS`（正常作答，引用全为 `public`）
- **跨版本多跳对比（`v1.13.1` vs `v2.5.1`）**：`PASS`（自动拆解 2 条版本子查询，同时召回两版父块）
- **RBAC 权限防越权（`guest` 请求 `internal`）**：`PASS`（0 内部引用泄露，触发安全拒答）
- **员工内部规范 + 权限隔离缓存**：`PASS`（命中 `internal` 文档，二次查询 `cache_hit=True` 且与 `guest` 隔离）
- **CRAG 最多 2 轮重试安全拒答**：`PASS`（伪造参数经 `2/2` 轮改写后安全拒答，0 幻觉）

### 3.4 阶段 4 全量 193 篇（2,670 子块 / 2,293 父块）40 题自动化消融评测
完整报告见 [eval/EVAL_REPORT.md](eval/EVAL_REPORT.md)，题库见 [eval/golden_dataset.json](eval/golden_dataset.json)（覆盖 `public_single_hop`、`cross_version_multihop`、`internal_policy`、`rbac_trap`、`hallucination_trap` 5 类共 40 题，内置 `data/eval_cache.db` SHA-256 缓存）：

| 实验配置 | 内部规范事实命中率 | 综合 Recall@5 | 误拒答率 | RBAC 零泄露 | 陷阱安全拒答率 | P50 / P95 延迟 (ms) | 上线门禁 (≥90%拒答) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `E0_dense_only`（纯向量基线） | 98.3% | 100.0% | 0.0% | **100.0%** | 21.4% (`hallucination 0%`) | 4,624 / 7,791 | **FAIL** |
| `E3_full_crag`（BM25 + Rerank + CRAG） | **100.0%** | 84.6% | 15.4% | **100.0%** | **100.0%** (`rbac 100%`, `trap 100%`) | 13,050 / 23,937 | **PASS** |

**实证工程 Trade-off 洞察：**
1. **RBAC 前置过滤零妥协**：无论是否开启 CRAG，Qdrant Payload 前置过滤均实现 **100% 内部文档零泄露**。
2. **内部 10 篇规范全命中**：开启 BM25 + Reranker + CRAG 后，企业内部精确参数/工单/阈值题命中率由 `98.3%` 提升至 **`100.0%`**，且跨版本源码对比题（`cmp-03`、`cmp-05`）经 CRAG 2 轮改写成功自愈恢复。
3. **安全性 vs 召回/延迟权衡**：严格 CRAG 裁判将陷阱与越权安全拒答率由 **`21.4% → 100.0%`**，同时带来 `15.4%` 保守误拒答与 P50 延迟上升（`4.6s → 13.1s`）——线上配合 **两级短路 Redis 语义缓存**（`1.2s / 7.2ms`）即可大幅摊薄高频查询延迟，后续可通过“分级 CRAG 置信阈值（高分直接跳过裁判）”进一步降低误拒答与延迟。

---

## 4. 快速开始（Windows PowerShell）

### 4.1 环境与依赖
```powershell
# 创建 Python 3.11 虚拟环境并安装依赖
uv venv --python 3.11 .venv
uv pip install -e ".[dev]"

# 复制配置模板并填入 LLM / EMBEDDING / RERANKER 三套独立 BASE_URL / API_KEY / MODEL
Copy-Item .env.example .env
```

### 4.2 启动基础设施与增量入库
```powershell
# 1. 启动 Qdrant (6333) 与 Redis (6379)
docker compose up -d

# 2. 预检变更与费用估算（0 外部 API 调用）
.\.venv\Scripts\python.exe -m src.ingestion.sync_pipeline --dry-run

# 3. 首批 30 篇快速入库（默认 INGEST_MAX_FILES=30；改为 --max-files 0 即可全量增量补齐 193 篇）
.\.venv\Scripts\python.exe -m src.ingestion.sync_pipeline
```

### 4.3 运行交互工作台、API、MCP 与测试
```powershell
# Streamlit 实时消融与父子高亮溯源工作台 -> http://localhost:8501
.\.venv\Scripts\streamlit.exe run src\ui\app.py

# FastAPI REST & SSE 流式服务 -> http://localhost:8000/docs
.\.venv\Scripts\uvicorn.exe src.api.server:app --port 8000

# FastMCP 工具服务端（供支持 MCP 的 Agent 客户端挂载）
.\.venv\Scripts\python.exe -m src.mcp.server

# 全量离线单元测试（Mock 外部 API，零费用）
.\.venv\Scripts\pytest.exe -v

# 5 场景一键冒烟（加 --offline 可零费用离线运行）
.\.venv\Scripts\python.exe scripts\smoke_test.py

# 阶段 4 消融评测预估与执行（先 --dry-run 估算调用量）
.\.venv\Scripts\python.exe -m src.evaluation.runner --dry-run
```

---

## 5. 仓库结构

```text
.
├── data/raw_docs/
│   ├── internal_policy/        # 10 篇 NovaAI 企业内部训练规范与排障手册 (.md, access_level=internal)
│   ├── v1.13.1/                # PyTorch v1.13.1 官方设计文档 (.rst) + data/optim 源码 (.py, public)
│   └── v2.5.1/                 # PyTorch v2.5.1 官方设计文档 (.rst) + data/optim 源码 (.py, public)
├── eval/
│   └── golden_dataset.json     # 40 题 5 场景黄金评测集
├── scripts/
│   ├── generate_internal_docs.py
│   ├── smoke_test.py           # 5 场景端到端冒烟（支持 --offline 与真实模式）
│   └── v0_ingest.py / v0_query.py  # 极简基线对比脚本
├── src/
│   ├── config.py               # Pydantic Settings（三套独立模型接口 + 5 消融开关）
│   ├── service.py              # RAGService 组合根（两级短路缓存 + 统一入口）
│   ├── ingestion/              # parser.py, chunker.py, contextualizer.py, sync_pipeline.py
│   ├── retrieval/              # embeddings.py, qdrant_store.py, reranker.py, hybrid_retriever.py
│   ├── agent/                  # llm_client.py, graph.py (LangGraph 多跳 + CRAG 闭环)
│   ├── cache/                  # semantic_cache.py (Redis RBAC+版本+消融隔离两级缓存)
│   ├── observability/          # langfuse_client.py (云端接入 + 静默降级)
│   ├── api/                    # server.py (FastAPI REST + SSE 流式推送)
│   ├── mcp/                    # server.py (FastMCP 3 工具服务端)
│   ├── ui/                     # app.py (Streamlit 消融开关 + 父子高亮溯源工作台)
│   └── evaluation/             # metrics.py, runner.py (阶段 4 缓存化消融评测引擎)
├── tests/                      # 29 项离线单元测试（全 Mock，零 API 费用）
├── ARCHITECTURE_WALKTHROUGH.md # 大白话架构导览与代码地图
└── docker-compose.yml          # Qdrant + Redis 容器编排
```

---

## 6. 简历项目描述参考（可直接微调复用）

> **PyTorch-Enterprise-RAG｜企业级多版本研发知识库 Agentic RAG 系统**
> - **多格式解析与全量增量索引**：构建覆盖 193 篇 PyTorch `v1.13.1`/`v2.5.1`（`.rst` 文档 + `ast` 源码解析）与企业内部规范（`.md`）的离线管道（2,293 父块 / 2,670 子块）；采用原子块保护实现代码块/表格零截断及 Parent-Child 父子分块（SQLite 回溯），结合文件 SHA-256 增量同步、RPM 节流退避与 Contextual/Eval 双 SQLite 缓存避免重复建库与评测开销。
> - **RBAC 混合检索与 LangGraph CRAG 编排**：基于 Qdrant 命名向量实现 `BAAI/bge-m3` + 本地 CPU `fastembed` BM25 的 RRF 混合召回与 `bge-reranker-v2-m3` 精排；通过前置 Payload 过滤 + 缓存命名空间实现 `guest`/`employee` **100% 零越权**；构建 LangGraph 跨版本多跳拆解与 CRAG 最多 2 轮改写/安全拒答闭环，在 40 题 5 场景全量评测中将内部规范事实命中率提升至 **100.0%**，陷阱与越权安全拒答率由 **21.4% 提升至 100.0%**（通过 ≥90% 上线门禁）。
> - **高可用服务化与性能优化**：封装 FastAPI SSE 流式接口、FastMCP 工具服务与 Streamlit 实时消融/父子高亮溯源工作台；实现权限隔离的两级短路 Redis 缓存（精确命中 `13.3s → 7.2ms` 零 Embedding 调用，近义语义命中 `1.2s`）及 Redis/BM25/Reranker/Langfuse 全链路优雅降级，配套 29 项全离线单元测试。
