# NovaAI DataLoader 并发与 `/dev/shm` 配额规范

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
