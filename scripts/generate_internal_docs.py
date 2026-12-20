"""Generate 10 NovaAI enterprise internal policy and runbook Markdown documents."""

from __future__ import annotations

from pathlib import Path

TARGET_DIR = Path(__file__).resolve().parents[1] / "data" / "raw_docs" / "internal_policy"

DOCS: dict[str, str] = {
    "01_cluster_ddp_nccl_spec.md": """# NovaAI 分布式训练 DDP / NCCL 集群规范

> 文档编号：NOVA-INFRA-001 | 密级：Internal | 适用范围：NovaAI 多机多卡 PyTorch 训练集群

## 1. 网络接口与通信端口规范

在 NovaAI 生产与研发训练集群上启动 `torchrun` / `DistributedDataParallel (DDP)` 任务时，必须遵守以下通信约束：

| 配置项 | 强制要求 | 说明与风险 |
| :--- | :--- | :--- |
| `NCCL_SOCKET_IFNAME` | `eth_rdma0` | 强制绑定 RDMA 高速管理网卡，禁止走默认 `eth0` 或容器桥接网口 |
| `MASTER_PORT` | `29510` – `29580` | 集群东西向防火墙放行区间；PyTorch 默认 `29500` 会被防火墙直接拦截导致初始化超时 |
| 跨机后端 (`backend`) | 强制 `nccl` | 跨机训练严禁使用 `gloo` 后端（仅允许单机 CPU 单元测试使用 `gloo`） |
| 跨机 > 4 节点（> 32 卡） | `NCCL_IB_TIMEOUT=22` 且 `TORCH_NCCL_ASYNC_ERROR_HANDLING=1` | 防止大规模集合通信假死或静默卡死，确保看门狗自动退出并释放 GPU |

## 2. NCCL 调试日志红线

1. **严禁常驻 `NCCL_DEBUG=INFO`**：生产与长周期实验作业中开启 `NCCL_DEBUG=INFO` 会产生海量标准输出，拖垮集中式日志采集并造成集合通信抖动。
2. **临时排障豁免**：仅允许在排障复现任务中临时设置 `NCCL_DEBUG=WARN`，且单次排障窗口不得超过 **30 分钟**，定位完毕后须立即恢复关闭状态。

## 3. 标准 `torchrun` 启动模板

```bash
export NCCL_SOCKET_IFNAME=eth_rdma0
export NCCL_IB_TIMEOUT=22
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
# 仅限 30 分钟以内临时排障时取消注释：
# export NCCL_DEBUG=WARN

torchrun \\
  --nnodes=8 \\
  --nproc_per_node=8 \\
  --master_addr="${MASTER_ADDR}" \\
  --master_port=29518 \\
  train.py --backend nccl
```
""",
    "02_dataloader_shm_policy.md": """# NovaAI DataLoader 并发与 `/dev/shm` 配额规范

> 文档编号：NOVA-INFRA-002 | 密级：Internal | 适用范围：PyTorch DataLoader 多进程数据加载作业

## 1. 按 GPU 机型限定的 `num_workers` 与 `/dev/shm` 基准

为避免宿主机共享内存打满引发 `Bus error (core dumped)` 及同机租户抖动，各机型单卡并发与默认共享内存配置如下：

| GPU 机型 | 单卡 `num_workers` 上限 | 默认容器 `/dev/shm` | 扩容审批路径 |
| :--- | :--- | :--- | :--- |
| T4 / L40S | `num_workers <= 4` | `8GiB` | 超默认需按需评估，不建议超配 |
| A100 / H800 | `num_workers <= 8` | `32GiB` | 超过 `32GiB`（硬上限 `128GiB`）须提飞书审批单 `INFRA-SHM-EXT` |

## 2. 持久化 Worker 与预取约束

1. 启用 `persistent_workers=True` 时，**必须同时配置 `prefetch_factor <= 4`**，防止预取队列无限堆积导致 `/dev/shm` 与宿主机 Page Cache 失控。
2. 申请 `/dev/shm` 超过 `32GiB` 且不超过 `128GiB` 上限时，必须在飞书审批单 `INFRA-SHM-EXT` 中注明单样本字节大小、Batch Size 及内存压测截图。

## 3. CUDA 上下文初始化红线

- **严禁在 `Dataset.__getitem__` 中初始化 CUDA Tensor 或调用 `torch.cuda.*` API**。在默认 `fork` 启动方式下，子进程继承 CUDA 上下文会直接触发 `RuntimeError: Cannot re-initialize CUDA in forked subprocess`，同时造成显存泄漏。
- 正确做法：在 `__getitem__` 中仅返回 CPU Tensor，由 `DataLoader(..., pin_memory=True)` 配合主训练循环中的 `.to(device, non_blocking=True)` 完成异步拷贝。

```python
loader = DataLoader(
    dataset,
    batch_size=32,
    num_workers=8,          # A100/H800 单卡上限 <= 8；T4/L40S 上限 <= 4
    pin_memory=True,
    persistent_workers=True,
    prefetch_factor=4,      # 开启 persistent_workers=True 时必须 <= 4
)
```
""",
    "03_oom_escalation_runbook.md": """# NovaAI CUDA OOM 自查与三级工单排障手册

> 文档编号：NOVA-RUNBOOK-003 | 密级：Internal | 适用范围：训练与推理集群 CUDA OOM 故障处置

## 1. 开发者一线自查清单

遇到 `torch.cuda.OutOfMemoryError` 时，须在提单前按顺序完成以下 3 项自查：

1. **按 PyTorch 版本配置分配器参数**：
   - PyTorch 2.x（如 `2.5.1`）：强制配置 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`。
   - PyTorch `1.13.1` 历史任务：配置 `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128`。
2. **显存碎片率诊断**：
   - 记录每步 `torch.cuda.memory_reserved() / torch.cuda.memory_allocated()`。
   - 当碎片率 `reserved/allocated` **连续 10 步大于 `1.45`** 时，直接判定为**严重显存碎片化**，优先检查动态 Shape、未及时释放的中间引用或缺失 `expandable_segments:True`。
3. **推理与验证路径检查**：
   - 核查验证/评测循环是否已使用 `torch.inference_mode()`（或至少 `torch.no_grad()`），杜绝评估阶段保留计算图。

## 2. 三级工单升级路线与 SLA

| 升级级别 | 触发条件 | 目标队列 / 责任人 | 响应 SLA | 必备附件 / 处置动作 |
| :--- | :--- | :--- | :--- | :--- |
| **L1 业务排障** | 完成自查后仍复现 OOM 或显存缓慢上涨 | `ML-ENG-SUPPORT` | `4h` | 训练脚本、分配器参数、连续 10 步 `reserved/allocated` 监控曲线 |
| **L2 基础设施深入排查** | 疑似分配器异常、跨卡显存不均衡或集群级问题 | `INFRA-GPU-P1` | `1h` | 必须附上 `torch.cuda.memory._dump_snapshot()` 导出的显存快照文件 |
| **L3 硬件故障隔离** | `dmesg` / 监控检出 ECC 双比特错或 **XID 31 / 48 / 79** | `@oncall-gpu-hw` | 立即响应 | 自动或手动为故障节点打上 `taint=hw-check` 驱逐调度并走硬件巡检 |

## 3. L2 显存快照采集代码片段

```python
import torch

torch.cuda.memory._record_memory_history(max_entries=100_000)
try:
    run_training_steps()
except torch.cuda.OutOfMemoryError:
    torch.cuda.memory._dump_snapshot("oom_snapshot.pickle")
    raise
```
""",
    "04_checkpoint_storage_policy.md": """# NovaAI Checkpoint 存储生命周期与安全加载规范

> 文档编号：NOVA-SEC-004 | 密级：Internal | 适用范围：模型权重持久化、共享与反序列化加载

## 1. 目录结构、命名规范与热存配额

1. **统一存储路径**：所有训练任务 Checkpoint 必须写入共享分布式存储：
   `/mnt/cephfs/checkpoints/<team_id>/<exp_id>/`
2. **标准文件命名**：强制采用定宽步数与验证集损失格式：
   `ckpt_step{step:07d}_val{loss:.4f}.pt`（示例：`ckpt_step0012500_val1.3420.pt`）。
3. **热存保留数量**：单个 `<exp_id>` 在 CephFS 热存目录下**最多保留 5 个最新或最优 Checkpoint**，超出部分须由训练框架自动滚动清理。

## 2. 2026 Q1 安全反序列化红线

- **自 2026 Q1 起，生产与研发代码强制要求使用 `torch.load(..., weights_only=True)`**，严禁对不受信任或跨团队产物执行默认 Pickle 反序列化。
- **格式优先级**：新建模型与对外发布权重**优先使用 `.safetensors` 格式**。
- **PyTorch 1.13 旧产物豁免**：若需加载历史 PyTorch `1.13.1` 生成的包含自定义对象/优化器状态的旧 Checkpoint 无法开启 `weights_only=True`，必须提前提交安全审批单 **`SEC-PT-LOAD`**，审批通过后仅限在隔离沙箱任务中完成格式转换。

## 3. 冷归档与自动销毁生命周期

| 阶段 | 触发时间 | 目标位置 / 动作 | 豁免标记 |
| :--- | :--- | :--- | :--- |
| 热存期 | `0 – 14 天` | `/mnt/cephfs/checkpoints/<team_id>/<exp_id>/`（最多留 5 个） | — |
| 自动冷归档 | 满 **14 天**未访问 | 自动迁移至 `oss://nova-cold-archive/` | — |
| 自动销毁 | 满 **90 天** | 从冷归档永久清理销毁 | 仅已打上 **`keep-forever`** 标签的里程碑产物豁免 |
""",
    "05_amp_bf16_precision_guide.md": """# NovaAI 混合精度训练（AMP / BF16 / FP16）工程规范

> 文档编号：NOVA-ML-005 | 密级：Internal | 适用范围：大模型与视觉/多模态混合精度训练

## 1. 按 GPU 架构选择数值精度与 `GradScaler`

| GPU 机型 | 强制默认精度 | `GradScaler` 策略 | 关键原因 |
| :--- | :--- | :--- | :--- |
| **A100 / H800** | 强制 `torch.bfloat16` | **禁用 `GradScaler`** | BF16 指数位与 FP32 一致，无需动态梯度缩放，避免不必要开销 |
| **T4 / V100** | 使用 `torch.float16` | 强制启用 `GradScaler(init_scale=65536.0, growth_interval=2000)` | FP16 易发生下溢/溢出，需稳态梯度缩放保护 |

## 2. 梯度缩放跌落告警与 Checkpoint 保护

在使用 `float16` + `GradScaler` 的训练任务中：
- 监控采集器须实时上报每步 `scaler.get_scale()`。
- 当 **`scale` 连续跌破 `128.0`** 时，系统自动触发数值不稳定告警，并**立即暂停覆盖最新 Checkpoint**，防止 NaN/发散权重污染已有健康存档。

## 3. 数值敏感算子强制 FP32 规约

为防止低精度累积误差引发 Loss Spike，以下三类数值敏感算子**必须显式包裹在 `torch.amp.autocast("cuda", enabled=False)` 中并以 FP32 计算**：
- `LayerNorm`（及 RMSNorm）
- `Softmax`（尤其是长序列 Attention Softmax）
- `CrossEntropyLoss`（及 LogSoftmax）

```python
with torch.amp.autocast("cuda", dtype=torch.bfloat16):
    hidden = backbone(x)
    with torch.amp.autocast("cuda", enabled=False):
        normed = layer_norm(hidden.float())
        probs = torch.softmax(normed, dim=-1)
        loss = torch.nn.functional.cross_entropy(normed, targets)
```
""",
    "06_torch_compile_prod_gate.md": """# NovaAI `torch.compile` 生产准入与缓存规范

> 文档编号：NOVA-ML-006 | 密级：Internal | 适用范围：上线 `torch.compile` 加速的训练与在线推理服务

## 1. 版本准入与 Graph Break 门禁

1. **最低版本门槛**：生产环境启用 `torch.compile` **仅限 `PyTorch >= 2.5.1`**；`v1.13.1` 历史环境严禁强行启用实验性编译路径。
2. **Graph Break 审计报告**：上线评审前，必须提交运行 `TORCH_LOGS="graph_breaks"` 生成的诊断日志，且**核心 `forward` 路径的 Graph Break 数量必须 `<= 2`**。

## 2. 场景化编译参数规范

| 业务形态 | 推荐参数组合 | 禁止项与原因 |
| :--- | :--- | :--- |
| 静态 Shape 在线推理 | `mode="reduce-overhead"` | 启用 CUDA Graphs 降低 Python 调度开销 |
| 变长序列 / 动态 Batch | `dynamic=True` | **禁用 `fullgraph=True`**，避免动态控制流或数据依赖分支直接抛出编译异常导致线上 500 |

## 3. 编译 Warmup 与持久化缓存

- 若首次启动编译 Warmup 耗时**超过 180 秒**，必须挂载宿主机 NVMe 并配置持久化 Inductor 缓存目录：
  `TORCHINDUCTOR_CACHE_DIR=/mnt/local_nvme/inductor_cache`
- 禁止在精简推理镜像（不含 `gcc`/`nvcc`）中启用 `torch.compile`（详见 `07_docker_image_cuda_matrix.md`）。

```bash
export TORCH_LOGS="graph_breaks"
export TORCHINDUCTOR_CACHE_DIR=/mnt/local_nvme/inductor_cache
python serve.py --compile-mode reduce-overhead
```
""",
    "07_docker_image_cuda_matrix.md": """# NovaAI 内部基础 Docker 镜像与 CUDA 版本矩阵

> 文档编号：NOVA-INFRA-007 | 密级：Internal | 私有镜像仓库：`registry.nova-ai.internal`

## 1. 官方维护镜像矩阵

所有训练与推理工作负载必须从内部私有仓库 `registry.nova-ai.internal` 拉取受管镜像，禁止引用公网 Docker Hub 未知 Tag：

| 镜像名与 Tag (`registry.nova-ai.internal/...`) | PyTorch 版本 | CUDA 版本 | Python 版本 | 定位与限制 |
| :--- | :--- | :--- | :--- | :--- |
| `pt-train:1.13.1-cu117-lts` | `1.13.1` | `11.7` | `3.10` | 历史维护分支，仅用于存量旧任务兼容，不再接收新特性 |
| `pt-train:2.5.1-cu124-v3` | `2.5.1` | `12.4` | `3.11` | **默认生产推荐**，预装完整 CUDA Toolkit、NCCL 与编译工具链 |
| `pt-infer:2.5.1-cu124-slim` | `2.5.1` | `12.4` | `3.11` | 精简推理镜像，**不含 `gcc`/`nvcc`，严格禁止启用 `torch.compile`** |

## 2. 依赖变更红线

1. **严禁在容器启动脚本（Entrypoint / Command）中执行在线 `pip install`**。在线装包会导致多节点版本漂移、冷启动超时及供应链安全风险。
2. 如需新增或升级 Python / 系统依赖，必须向基础设施仓库 **`infra/base-images`** 提交 PR，经安全扫描与镜像构建流水线签发新 Tag 后统一升级。
""",
    "08_gpu_quota_preemption_rules.md": """# NovaAI GPU 算力配额、Spot 抢占与闲置回收规则

> 文档编号：NOVA-FINOPS-008 | 密级：Internal | 适用范围：集群调度队列与成本治理

## 1. 队列分级配额与抢占策略

| 队列名称 | 单人卡数上限 | 计费折扣 | 抢占属性与优雅退出协议 |
| :--- | :--- | :--- | :--- |
| `prod-guaranteed` | **16 卡** | 1.0x 原价 | **不可抢占**，用于核心上线训练与高优基线实验 |
| `spot-elastic` | **64 卡** | **0.35 折** | 可被高优任务抢占；抢占时先发送 `SIGTERM`，给予 **120 秒优雅保存窗口**，超时后强制发送 `SIGKILL` |

## 2. 抢占信号处理要求

提交至 `spot-elastic` 队列的训练任务必须注册 `SIGTERM` 信号处理器，在 **120 秒** 窗口内完成异步 Checkpoint 落盘与指标上报，避免进度回滚。

## 3. 低利用率自动回收（`gpu-reaper`）

- 巡检守护进程 **`gpu-reaper`** 持续监控所有运行中 Pod 的平均 GPU 利用率。
- 当任务**连续 3 小时 GPU 利用率低于 `5%`** 时，`gpu-reaper` 会自动向任务提交人发送**飞书告警提醒**。
- 若发出提醒后 **30 分钟内未在飞书卡片点击续期或恢复负载**，系统将自动回收释放该任务占用的 GPU 资源。
""",
    "09_dataset_compliance_security.md": """# NovaAI 训练数据合规与安全访问红线

> 文档编号：NOVA-SEC-009 | 密级：Internal | 适用范围：数据集挂载、模型权重同步、隐私脱敏与日志审计

## 1. 数据集与预训练模型只读访问规范

1. **训练数据集只读挂载**：所有共享训练语料统一以只读模式挂载在 **`/mnt/datasets_ro/`**，严禁在训练脚本中尝试修改或回写该目录。
2. **禁止计算节点直连 Hugging Face 下载**：训练与推理计算节点均处于隔离内网，严禁在代码中直接访问外网 Hugging Face Hub 下载权重或分词器。
3. **标准同步流程**：需要引入外部开源模型或数据集时，必须提交工单 **`MODEL-SYNC`**，由平台侧完成许可证与病毒扫描后同步至内部只读仓库 **`/mnt/models_ro/`**。

## 2. PII 脱敏与可观测日志红线

- **对话日志脱敏**：任何包含用户真实对话记录的语料在进入训练或微调管道前，必须经过内部脱敏组件 **`nova-pii-scrubber`** 处理（清除手机号、身份证号、邮箱、API Token 等敏感字段）。
- **日志与 Langfuse 禁令**：**严禁在应用日志、异常堆栈或 Langfuse Trace 中打印任何 API 密钥、数据库凭证及未经脱敏的原始 PII 数据**。所有配置密钥必须通过环境变量注入并在内存中使用脱敏类型包裹。
""",
    "10_model_release_eval_gate.md": """# NovaAI 模型上线复现性、评测门禁与灰度回滚规范

> 文档编号：NOVA-RELEASE-010 | 密级：Internal | 适用范围：模型与 RAG 系统生产发布审批

## 1. 离线评测复现性要求

1. 所有离线回归评测必须统一固定随机种子 **`SEED=42`**，确保同版本代码可复现。
2. 若因特定 GPU 原子操作（如部分 Scatter/Gather 算子）无法启用完全确定性模式而申请豁免，必须**独立重复运行 3 次**并同时上报**均值与方差（mean ± std）**。

## 2. 上线评测门禁硬指标

任意一项指标不达标将自动阻断发布流水线：

| 门禁维度 | 强制阈值 | 校验说明 |
| :--- | :--- | :--- |
| 核心准确率（Accuracy / F1） | 相比线上基线**下降不超过 `0.5%`** | 覆盖标准评测集与核心业务切片 |
| 陷阱 / 越权 / 幻觉拒答率 | **不低于 `90%`** | 针对知识库未覆盖与无权限问题必须安全拒答 |
| 端到端 P95 延迟 | 相比线上基线**增幅不超过 `15%`** | 在同规格压力测试条件下测得 |

## 3. 灰度放量与应急回滚协议

- **四阶段灰度放量**：发布必须严格按 **`5% -> 20% -> 50% -> 100%`** 阶梯放量，每阶段观察核心指标无异常后再推进。
- **5 分钟熔断回滚**：任一灰度阶段若观测到 **5 分钟内接口错误率超过 `1%`**，值班发布负责人必须在 **5 分钟内执行 `rollback_release.sh`** 完成一键回滚并拉起复盘。

```bash
# 紧急回滚命令（5 分钟内错误率 > 1% 时立即执行）
./scripts/rollback_release.sh --service pytorch-rag-prod --reason "error_rate_gt_1pct"
```
""",
}


def main() -> None:
    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    for filename, content in sorted(DOCS.items()):
        out_path = TARGET_DIR / filename
        out_path.write_text(content.strip() + "\n", encoding="utf-8")
    print(f"[generate_internal_docs] Generated {len(DOCS)} markdown files in {TARGET_DIR}")


if __name__ == "__main__":
    main()
