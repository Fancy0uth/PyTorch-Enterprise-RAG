# NovaAI CUDA OOM 自查与三级工单排障手册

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
