# NovaAI 内部基础 Docker 镜像与 CUDA 版本矩阵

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
