# V2 开发记录

## Phase 7 · 2026-12-25
从 main/v1.0 148e887 建 v2-dev。保留本机未提交交接，移入 d00714d 的窗口检查。原 CPU 环境不动。reports/v2/audit 保存硬件、安装、参考源码获取与失败记录。三种交错顺序旧版均失败（pytest vision_tests/test_interleave.py --config configs/yolox.yaml，exit 1），每帧单独携带比例后 vision_tests 17 passed（exit 0）。新 GPU 环境矩阵乘法与 Builder 成功。详情见环境、源码调研。

## Phase 8–10 · 本机闭环

- e8c37e9，GPU 环境 scripts/v2_smoke.py 返回 0，smoke-29e83ec3f76b4007ab3991750632d2e4。FP32 单图全部达到 V1 allclose，CUDA EP 263 事件。686bed0，scripts/v2_build.py 后接 export、fp16、minmax、entropy 各 0。新导出 SHA 与 V1 完全一致。plan 放 artifacts/v2，未覆盖 V1。
- 3428fd2 串行 C++ Release 100 帧通过。9bdcf79 新增有界异步队列，自动整理 include 后 bcrypt.h 排在 Windows 类型之前，编译失败见 audit/release2.txt。9a3f9de 修复后 Release 与 Debug 各 100 帧、worker_test 各 25 周期通过，WSL g++ ASan/UBSan 通过。TSan 两次启动均 unexpected memory mapping，未通过验证。
- 81f959c 运行 python -m testbench_vision.validation（122652-accuracy-3f2950），全 Conv 的两个 INT8 精度门禁失败，返回 1。7879473 的 scripts/v2_diagnose.py 训练区诊断返回 0。12a6712 增补固定颈部 QDQ，scripts/v2_build.py neck 和诊断成功（123026-activations-99a3d5）。123033-accuracy-d6a2e2 复验仍按原预算拒绝两项，返回 1。neck、FP16、FP32、C++、三种绑定通过。上述本机路径均以 reports/v2/20261225- 为前缀。各自 run.json 记录启动时 HEAD，构建任务与非性能测试可能同时运行。
- 7808856 GPU 独立套件 29 passed，报告在 reports/v2/gpu1。scripts/v2_profile.py 实际生成 ORT、torch、trtexec、Nsight 两条时间线（123115-profile-f2af94），三条外部命令均 0。TRT 提示默认流引入同步，正式对照增加非默认流。

## Phase 11 · 在途

1e74fe3 启动 python -m testbench_vision.evidence，122508-soak-4458a6，27,030 帧，30 FPS、容量 2、拒绝新帧、一个工作线程。早期存在其他构建、采样和验证负载。正式性能测试在持续运行退出后单独进行。V1 交接文档保留原状。
