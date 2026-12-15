# 面试练习 · 从一次判决追到源码

## 60 秒介绍

目标是让一次模型更新在相同测试条件下回答四个问题。数据与制品是否可信？导出前后输出是否一致？模型对标签是否有效？代价与失败原因是什么？EON 提供有通信语义、带点标签且能公开获取的合成序列。轻量卷积自编码器让 CPU 可重复运行，无需训练期正样本。pytest 原生收集、隔离和报告能同时覆盖数据、制品与平台。ORT 可读标准计算图，与 PyTorch 分开执行，让转换问题有可对照的参考。

原部署项目对 TinyCNN、分类输出和图像预处理有具体假设。pytest-torch 擅长模型契约，Polygraphy 示范后端比较。三者没有直接提供本任务的时间切分、指标口径和受控故障对照。因此参考协议、生命周期和 hook 思路重写。先读 docs/source_review.md，再看 git show baseline-functional 和 git diff test-platform-v1 optimized-test-platform-v1 -- src。

## 走读一条测试

1. 在仓库根运行 python -m pytest --config configs/eon.yaml -m parity -v。根 conftest.py 的 pytest_addoption 注册选项；pytest_configure 经 config.load_config 读 YAML，保存哈希、机器信息和计数器。pytest_generate_tests 只给使用 pair 的函数一对 torch→ort。参数化比函数内部循环更便于单独重跑。
2. session fixture pool 持有 Pool，function fixture bench 借用配置副本和隔离视图。Scope 决定构造与销毁时机；裸 session 共享可变对象会把上个测试改动带进下一个测试。cache.py::Pool.use 对配置、数据、manifest、模型字节计算指纹，退出检查参数版本和训练状态。tests/integration/test_cache.py 会主动改权重、DataFrame 和配置验证隔离。
3. resources.Resources.__init__ 调 Registry.metadata 和 AnomalyDetectionTask.load_dataset。eon.load 先验哈希再解析 8544×21 DataFrame。2 月前 2016 点提供均值 3399.1567、标准差 2176.6188，后 672 点校准 577 个无异常窗口，阈值 1.42810035。3 月共享子序列故弃用。4 月 2880 点产生 2785 个完整窗口，首个标签为 4 月 1 日 23:45。当前点参与打分，模型内部遮住末 8 点，推理无未来信息。
4. tasks.preprocess 返回键 kpi 的 float32 数组 [2785,1,96]。session(name) 懒加载，backends.check 绑定 batch，Torch 用 eval + inference_mode，ORT 核对 CPUExecutionProvider 和图输入输出。eval 改变训练相关层行为，inference_mode 关闭梯度追踪。ONNX opset 17 描述算子与张量关系，checker 通过仅表示结构合法。Execution Provider 是 ORT 的执行实现，指定失败不能静默改设备。
5. test_parity 在同一 x 上得到 reconstruction；compare.py 先验名称与 shape 再算逐元素差。近零处相对误差放大，因此同时检查 atol + rtol × |参考值| 和最大绝对差。AP 衡量全阈值排序，F1 依赖冻结阈值。本例预测一致 100% 仍有 59 次误报，两端可能一起犯错。
6. quality.parity 或 quality.regression 超预算抛 GateError。pytest_runtest_makereport 按 setup/call/teardown 聚合，pytest_sessionfinish 输出 JSON，pytest-html 与 JUnit 插件各自生成报告。用 tests/integration/test_release.py 看真实 1 轮弱候选如何被拒绝，预期的拒绝是平台测试成功。
7. python -m pytest tests/faults -q 后运行 python scripts/reproduce_failure.py --case F11。faults.inject 修改临时副本或行为，exercise 不接收 ID，diagnostics.classify 据阶段与消息分类。输入重建后验哈希、异常类型和分类。堆栈说明哪里报错，分类只能提示排查方向。

## 技术追问

- 为什么不只比 accuracy？33 个异常占 2785 点的约 1.18%，全报正常也有约 98.82% accuracy。TP=25、FP=59、FN=8，F1=2TP/(2TP+FP+FN)。时间点相互相关，报告不能等价为 33 个独立异常事件。
- 如何防止测试泄漏？训练脚本只从 2 月取拟合与校准窗口，清单锁定数据 SHA、模型参数和版本。重复回归不据 4 月调门槛。后续改进需新留出集，先在训练内做时序交叉验证。
- pytest.raises、Mock、monkeypatch 分别做什么？test_invalid 检查输入拒绝，test_context_cleanup 用 Mock Registry 观察异常释放，test_file_change 用 monkeypatch 临时替换路径。F14 模拟 provider 缺失，F17 抛执行异常，不算真实 GPU 实验。正常对照防止无条件拒绝也得到高检出。
- 为什么有两种提速？EXP02 固定 54 条用例与输出，少做资源构造，进程启动仍占时。EXP05 测相同批量、线程的后端变化。P95 与 P99 是分位数，150 次时 P99 对少数抖动敏感。吞吐用总窗口数除总秒数，不取每批倒数的平均。warmup 排除首次分配，另报加载和冷启动。进程 RSS 包括库和缓存，不是张量大小。CPU 同步，GPU 需单独处理异步和传输。
- Profiling 如何与 benchmark 配合？先无插桩计时，再单独看算子累计耗时，回到相同输入验证。INT8 用训练窗口定标，可能引入饱和及转换开销。必须同时看体积、延迟和 F1，不能从位宽推断加速。
- 为什么把 pytest 入口移到根？显式 YAML 路径存在时，pytest 早期路径解析未发现 tests 下的选项，退出码 4。根级注册后按同一命令重新收集并验证。查看 experiments/acceptance/initial-cli-error.log。

## 贡献复盘练习

|问题|可展示改动与原始证据|继续追问|
|---|---|---|
|分类耦合|B0 的 argmax 与当前 tasks.py、backends.py|第二种任务还要改哪些文件？见 architecture.md|
|重复加载|B2 逐例，B3 Pool，efficiency.csv|为什么解析只一次却还读文件？内容指纹需要校验|
|手动编排|run_experiments.py 的 split 四个进程与单进程|如何证明没少跑？核对 nodeid、实际指标和窗口计数|
|漏检|faults.csv 中 F03–06、11、13、15、18|规则是否泛化？需未见缺陷与更多对照|
|性能|benchmark.csv 中一线程与两线程|小模型增加线程可能有调度成本，不能仅靠曲线断言因果|
|诊断|replay.csv 和 F11 包|复现成功与定位正确独立判定，人工耗时还未测试|

以上为 AI 辅助完成的工程记录。个人面试前可独立完成一次故障扩展、手算一次统计量并记录复跑差异，按实际参与程度说明贡献。

## 扩展追问

- 为什么 INT8 文件反而更大？这个图只有约 16 KB，QDQ 节点、尺度和零点也占空间。观察到量化算子并不能证明整张图都变快。4 个决策点不同但 F1 一样，可以回看逐点一致率和 AP。
- 视觉扩展的复用边界？共用命名张量、工厂、计时、比较、pytest 生成与报告；新增适配器承担 BGR 和原坐标恢复，独立注册表负责预训练权重。20 张子集的 mAP 不可与全量榜单对比。
- C++ 和 Python 比较了什么？同一已标准化 FP32 窗口、同一 ONNX 文件和 ORT 1.23.2。通过输入输出名称与 shape 检查，三种批量都零差异。该测试隔离了绑定层和序列化问题，不证明 C++ 端到端更快。
