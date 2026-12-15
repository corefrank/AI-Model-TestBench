# 架构和运行边界

```mermaid
flowchart TD
  Y[configs/eon.yaml] --> P[pytest hooks + fixtures]
  P --> R[session Pool / per-test view]
  R --> T[AnomalyDetectionTask]
  R --> B[Backend factory]
  M[Registry + manifest] --> T
  M --> B
  D[verified EON] --> T
  T -->|TensorDict| B
  B -->|reconstruction| T
  T --> G[metrics / parity / regression]
  G --> J[pytest reports + JSON]
  F[isolated fault scenarios] --> G
  F --> A[failure bundle / replay]
```

以下包路径相对 src/ai_model_testbench。训练、导出、冻结、测试四个独立命令。训练时 training.py 调 eon.py 读固定 SHA 数据，按时间切 2016 / 672 / 排除 2976 / 2880 行。只对前 21 天拟合总体均值和标准差，后 7 天正常分数 P98 作为经验报警预算。此预算不保证 4 月恰好 2% 误报。所有窗口在各自分区内构造。每个时间点只采一个截至当前的窗口，丢弃每段最初 95 点。无跨界补历史、无未来信息、无事件级补分。

registry.py 的 Autoencoder 将 [B,1,96] 最后 8 点遮零，两个卷积池化块得到 [B,4,24]，经 12 维瓶颈与两次转置卷积恢复原形状。损失为全窗口 MSE 加末 8 点 MSE。模型内部 mask 为 buffer，导出时保留。单点分数为末端标准化重构残差平方，严格大于阈值报异常。异常任一方向均为正类。AP 为 sklearn.average_precision_score，即按召回增量加权的 precision，FPR 分母只含正常点。

Registry 按模型名与版本定位 manifest，包含数据提交、文件 SHA、输入输出、训练参数和阈值。相对路径限制在该版本目录，PyTorch weights_only + strict，ORT 仅 CPU，核对图元数据与激活 provider。哈希防意外改写，未提供签名信任根，不能信任外部替换的一整套 manifest 与权重。后端接受命名字典，校验静态维、跨输入/输出共享动态维、有限值和 dtype。当前图仅一个输入输出，通用字典检查另有多输入单测。CPU 调用同步，无 H2D/D2H。torch 线程为进程全局，本实现串行运行。

Pool.use 以完整配置、数据、manifest 和后端文件内容指纹决定失效。每次仍校验字节，节省的是 CSV 解析、建窗和会话创建。缓存值以只读 NumPy 视图、隔离的 DataFrame/任务副本提供。退出检查参数/buffer 版本与训练模式，关闭或改变模型则销毁。只允许经过评审的进程内用例，无法防蓄意改写底层存储。性能与版本测试重新建会话，避开缓存污染冷启动。

新增后端需实现 backends.Backend.load/run 和工厂注册、声明兼容设备与元数据并增加配置校验及契约测试。新增任务应实现 tasks.Task，将加载、输入生成、真值对齐、扰动和指标放入适配层，扩展 config、Registry 构造器、Resources 和任务专属断言。现有 benchmark.measure 可直接复用，evaluation.performance 的窗口切片仍为时序专用。P0 仅验证时序任务。后续视觉接入使用单独的 VisionRegistry 与 session fixture，修改范围见 [扩展报告](extensions.md)。
