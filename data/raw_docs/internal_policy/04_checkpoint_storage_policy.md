# NovaAI Checkpoint 存储生命周期与安全加载规范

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
