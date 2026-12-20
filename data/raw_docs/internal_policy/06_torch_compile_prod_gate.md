# NovaAI `torch.compile` 生产准入与缓存规范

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
