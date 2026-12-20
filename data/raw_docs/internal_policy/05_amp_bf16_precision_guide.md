# NovaAI 混合精度训练（AMP / BF16 / FP16）工程规范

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
