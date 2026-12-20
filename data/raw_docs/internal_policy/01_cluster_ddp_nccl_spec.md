# NovaAI 分布式训练 DDP / NCCL 集群规范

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

torchrun \
  --nnodes=8 \
  --nproc_per_node=8 \
  --master_addr="${MASTER_ADDR}" \
  --master_port=29518 \
  train.py --backend nccl
```
