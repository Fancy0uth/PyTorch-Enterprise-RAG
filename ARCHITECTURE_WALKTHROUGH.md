# PyTorch-Enterprise-RAG 架构导览与代码地图

> 本文档用大白话讲清整套企业级 Agentic RAG 系统的数据流向，以及仓库里每个核心文件的职责，方便你先跑通系统看效果，再逐块精读源码。

---

## 1. 一句话看懂系统全景

普通玩具版 RAG（比如我们的 `scripts/v0_*.py`）只做“固定字数硬切 + 单纯向量搜索 + 调大模型”，在企业真实场景里会遇到五个致命问题：
1. **代码块和表格被拦腰切碎**，检索出来缺头少尾；
2. **权限裸奔**，外部访客（`guest`）可能把公司内部排障手册搜出来；
3. **跨版本问题答串**，把 PyTorch `v1.13.1` 和 `v2.5.1` 的 API 混为一谈；
4. **检索没搜准就瞎编**（幻觉），或者单路向量漏掉精确符号名（如 `TORCH_NCCL_ASYNC_ERROR_HANDLING`）；
5. **每次改文档全量重建**，重复烧 Embedding 和 LLM 费用。

`PyTorch-Enterprise-RAG` 用三条链路系统性解决上述问题：
- **离线增量建库管道（阶段 1）**：结构感知解析 + 父子双层分块 + SHA-256 缓存/增量同步 + Qdrant 双路索引。
- **在线 Agentic 检索引擎（阶段 2）**：RBAC 前置过滤 + Dense/BM25 RRF 混合召回 + 跨编码器精排 + LangGraph 多跳拆解与 CRAG 最多 2 轮改写/安全拒答闭环。
- **企业服务与可视化层（阶段 3）**：权限+版本隔离的 Redis 语义缓存 + 全链路优雅降级 + FastAPI SSE 流式接口 + FastMCP 工具服务 + Streamlit 实时消融与父子高亮溯源工作台。

---

## 2. 离线建库管道数据流（文档 → 混合向量库）

```mermaid
flowchart TD
    A["data/raw_docs/<br/>v1.13.1 | v2.5.1 | internal_policy"] --> B["scan_raw_docs<br/>放行 .rst/.md/.py + 自动打 RBAC/版本标签<br/>INGEST_MAX_FILES=30 优先全量 internal_policy"]
    B --> C["SyncManifestStore (sync_manifest.db)<br/>按文件 SHA-256 对比：新增 / 修改 / 删除 / 未变"]
    C -- "未变更" --> SKIP["直接跳过（零开销）"]
    C -- "删除 / 修改" --> DEL["清理 Qdrant 旧向量 + SQLite 旧父块"]
    C -- "新增 / 修改" --> P["parse_document 结构感知解析<br/>.rst 标题栈+保护代码块/表格<br/>.md 标题栈+保护围栏/表格<br/>.py stdlib AST 按类与函数切分"]
    P --> CH["Parent-Child 父子分块<br/>父块 ~1024 tok（保上下文完整）<br/>子块 ~256 tok（保检索精准）"]
    CH --> PS[("SQLite ParentStore<br/>data/parent_store.db")]
    CH --> CTX["Contextualizer（可选开关）<br/>为子块补 30-50 字背景前缀<br/>SHA-256 命中 contextual_cache.db 零重复付费"]
    CTX --> EMB["双路编码<br/>Dense: 在线 HTTP BAAI/bge-m3<br/>Sparse: 本地 CPU fastembed BM25"]
    EMB --> QD[("Qdrant Hybrid Collection<br/>Named Vectors: dense + sparse<br/>Payload Index: doc_version, access_level, file_path")]
```

**大白话解读：**
- **为什么分父块和子块？** 用 256 字左右的小“子块”做搜索，命中精准；但真正喂给大模型回答时，拿 `parent_id` 去 SQLite 捞回 1024 字的完整“父块”，防止大模型断章取义。
- **为什么有三个本地 SQLite 库？**
  - `parent_store.db`：存父块原文，支持按 `parent_id` 秒级回溯。
  - `contextual_cache.db`：按 `sha256(doc_version + file_path + chunk_text)` 缓存上下文前缀，重建索引绝不重复花 LLM 钱。
  - `sync_manifest.db`：记录每个文件的 SHA-256 指纹，增量同步时“没改就跳过，改了先删旧再写新，删了就同步清理”。

---

## 3. 在线问答与安全防线数据流（提问 → 溯源回答）

```mermaid
flowchart TD
    Q["用户提问 + 身份(guest/employee) + 版本 + 消融开关"] --> CACHE["Redis 语义缓存<br/>按 role + doc_version + 消融开关指纹严格隔离"]
    CACHE -- "精确(<20ms)或余弦 >= 0.86 命中" --> OUT["秒级返回（标注 cache_hit=True）"]
    CACHE -- "未命中或 Redis 降级" --> DEC["LangGraph 1: decompose<br/>跨版本/多跳问题拆解为 1~3 个子查询"]
    DEC --> RET["LangGraph 2: retrieve<br/>Qdrant RBAC 前置过滤（guest 锁死 public）<br/>Dense + BM25 RRF 融合 -> 回溯父块 -> BGE 精排"]
    RET --> GRD["LangGraph 3: grade (CRAG 裁判)<br/>评估召回证据是否足够回答问题"]
    GRD -- "sufficient 充分" --> GEN["LangGraph 4: generate<br/>拼装父块上下文 + 生成带 [1][2] 引用回答"]
    GRD -- "insufficient 且 retry < 2" --> REW["LangGraph 5: rewrite<br/>提炼 API 符号/报错词改写查询 (retry+1)"]
    REW --> RET
    GRD -- "insufficient 且 retry >= 2" --> REF["LangGraph 6: refuse<br/>安全拒答，绝不编造幻觉或泄露内部规范"]
    GEN --> WRITE["写回对应权限命名空间的 Redis 缓存"] --> OUT
    REF --> OUT
```

**关键防呆与优雅降级矩阵：**
- **权限零越权**：`guest` 角色在 Qdrant 前置 Filter 层就硬锁 `access_level == "public"`（即使传 `doc_version="internal"` 也必然返回空集）；Redis 缓存命名空间包含 `role`、`doc_version` 和 4 个消融开关，杜绝串权和串实验。
- **组件优雅降级**（任何非核心外部依赖挂掉都不会让系统 500 崩溃）：
  - Redis 宕机 → 自动降级为透传模式（标记 `cache_degraded`）。
  - 本地 BM25 异常或关闭 → 自动退化为纯 Dense 检索（标记 `bm25_degraded`）。
  - Reranker API 超时/未配置 Key/关闭 → 自动退化为 RRF 原始排序（标记 `reranker_degraded`）。
  - Langfuse 未配置或网络失败 → 自动静默降级为 No-Op Span，不阻塞主链路。

---

## 4. 核心文件职责地图

### 配置与组合根
| 文件路径 | 核心职责（大白话） |
| :--- | :--- |
| `src/config.py` | Pydantic 配置中心：把 LLM、Embedding、Reranker 拆成三套独立 `BASE_URL/API_KEY/MODEL`，集中管 `INGEST_MAX_FILES` 和 5 个消融开关 |
| `src/service.py` | 全局组装入口 `RAGService`：把检索、LangGraph Agent、Redis 缓存粘合在一起，FastAPI / FastMCP / Streamlit / 冒烟脚本共用同一套核心逻辑 |
| `docker-compose.yml` | 本地一键起 `qdrant`（向量库）和 `redis`（语义缓存），持久化卷统一落在 `docker_data/` |

### 阶段 1：离线解析与增量索引管道
| 文件路径 | 核心职责（大白话） |
| :--- | :--- |
| `src/ingestion/models.py` | 统一数据结构：`RawDocument`、`AtomicBlock`、`ParsedSection`、`ParentChunk`、`ChildChunk` |
| `src/ingestion/parser.py` | 目录扫描 + RBAC/版本打标 + `.rst`/`.md`/`.py`(AST) 三种结构感知解析器，把代码块与表格标成不可拆分的原子块 |
| `src/ingestion/chunker.py` | Parent-Child 父子分块器（严格不劈开代码块和表格）+ 本地 SQLite `ParentStore` |
| `src/ingestion/contextualizer.py` | Contextual Retrieval 上下文前缀增强：SQLite SHA-256 缓存 + 未命中调用次数预估 + 异步限流 |
| `src/retrieval/embeddings.py` | 抽象解耦双路编码器：在线 HTTP `OpenAIDenseEmbedder`（bge-m3）+ 本地 CPU `FastEmbedBM25Embedder` |
| `src/retrieval/qdrant_store.py` | Qdrant 混合集合管理（`dense` + `sparse` 命名向量、`doc_version`/`access_level`/`file_path` 索引、RBAC 前置过滤与 RRF 搜索） |
| `src/ingestion/sync_pipeline.py` | 基于文件 SHA-256 的增量同步总管（支持 `--dry-run` 预估变更与费用，改删文件先清旧再写新） |

### 阶段 2：在线混合检索、精排与 LangGraph CRAG
| 文件路径 | 核心职责（大白话） |
| :--- | :--- |
| `src/retrieval/reranker.py` | 在线 HTTP 跨编码器精排客户端（兼容 SiliconFlow / Jina / Cohere `/rerank` 接口，对接 `BAAI/bge-reranker-v2-m3`） |
| `src/retrieval/hybrid_retriever.py` | 在线检索器：RBAC 过滤 + RRF 召回 + `ParentStore` 父块回溯 + Reranker 精排 + 优雅降级标记 |
| `src/agent/llm_client.py` | OpenAI 兼容 Chat LLM 同步与流式接口封装 + 容错 JSON 提取 |
| `src/agent/graph.py` | LangGraph 状态机：`decompose -> retrieve -> grade -> rewrite(最多2轮) -> generate / refuse`，同时支持 SSE 事件流 |
| `src/observability/langfuse_client.py` | Langfuse 云端免费版可观测接入，未配置或网络异常时 100% 静默降级 |

### 阶段 3：缓存、API、MCP、工作台与验证脚本
| 文件路径 | 核心职责（大白话） |
| :--- | :--- |
| `src/cache/semantic_cache.py` | Redis 权限+版本+消融指纹隔离的两级缓存（精确命中 + 余弦相似度语义命中 + 故障优雅降级） |
| `src/api/server.py` | FastAPI 服务端：`GET /health`、`POST /api/v1/query`、`POST /api/v1/query/stream`（SSE 推送节点轨迹、引用与流式 Token） |
| `src/mcp/server.py` | FastMCP 工具服务端：把 `search_pytorch_knowledge`、`ask_pytorch_rag`、`list_knowledge_versions` 暴露给任意 MCP Agent 客户端 |
| `src/ui/app.py` | Streamlit 交互工作台：支持切换 `guest`/`employee`、实时拨动 4 个消融开关、查看 LangGraph 轨迹和“父块内黄色高亮命中子块”的溯源视图 |
| `scripts/smoke_test.py` | 5 场景一键冒烟脚本（公开单跳、跨版本对比、guest 越权拦截、employee 内部规范+缓存命中、CRAG 2 轮后安全拒答），支持 `--offline` 零费用验证 |
| `scripts/v0_ingest.py` / `v0_query.py` | 极简裸奔版基线脚本，用于与正式系统做直观效果对比 |

### 离线单元测试套件（全部 Mock 外部 API，零费用）
- `tests/test_config.py`：配置拆分、密钥脱敏与消融开关校验。
- `tests/test_v0_scripts.py`：极简 `v0` 脚本端到端冒烟验证。
- `tests/test_ingestion.py`：`.rst` 代码块/`.md` 表格零截断、Python AST 切分、RBAC 打标、Contextual 缓存零重复请求、SHA-256 增量同步（增/改/删/跳/dry-run）。
- `tests/test_retrieval_agent.py`：RBAC 强隔离、BM25/Reranker 降级、跨版本多跳拆解、CRAG 重试恢复与 2 轮上限安全拒答、Langfuse 静默降级。
- `tests/test_service_layer.py`：Redis 权限/版本/消融缓存隔离与故障降级、FastAPI SSE 事件流、FastMCP 工具注册与 RBAC、Streamlit 父子高亮 XSS 防护、5 场景冒烟全通。

---

## 5. 推荐源码精读顺序（跑通后再看）

1. 先读 `src/config.py` → 掌握全局配置与消融开关。
2. 再读 `src/ingestion/parser.py` & `chunker.py` → 看懂“原子块保护 + 父子分块”。
3. 再读 `src/retrieval/qdrant_store.py` & `hybrid_retriever.py` → 看懂“RBAC 前置过滤 + RRF + 父块回溯 + 精排”。
4. 最后读 `src/agent/graph.py` & `src/cache/semantic_cache.py` → 看懂“LangGraph CRAG 闭环 + 权限隔离语义缓存”。
