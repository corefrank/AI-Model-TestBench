# V2 开发记录

## Phase 7 · 2026-12-25
从 main/v1.0 148e887 建 v2-dev。保留本机未提交交接，移入 d00714d 的窗口检查。原 CPU 环境不动。reports/v2/audit 保存硬件、安装、参考源码获取与失败记录。三种交错顺序旧版均失败（pytest vision_tests/test_interleave.py --config configs/yolox.yaml，exit 1），每帧单独携带比例后 vision_tests 17 passed（exit 0）。新 GPU 环境矩阵乘法与 Builder 成功。详情见环境、源码调研。

## Phase 8–10 · 本机闭环

- e8c37e9，GPU 环境 scripts/v2_smoke.py 返回 0，smoke-29e83ec3f76b4007ab3991750632d2e4。FP32 单图全部达到 V1 allclose，CUDA EP 263 事件。686bed0，scripts/v2_build.py 后接 export、fp16、minmax、entropy 各 0。新导出 SHA 与 V1 完全一致。plan 放 artifacts/v2，未覆盖 V1。
- 3428fd2 串行 C++ Release 100 帧通过。9bdcf79 新增有界异步队列，自动整理 include 后 bcrypt.h 排在 Windows 类型之前，编译失败见 audit/release2.txt。9a3f9de 修复后 Release 与 Debug 各 100 帧、worker_test 各 25 周期通过，WSL g++ ASan/UBSan 通过。TSan 两次启动均 unexpected memory mapping，未通过验证。
- 81f959c 运行 python -m testbench_vision.validation（122652-accuracy-3f2950），全 Conv 的两个 INT8 精度门禁失败，返回 1。7879473 的 scripts/v2_diagnose.py 训练区诊断返回 0。12a6712 增补固定颈部 QDQ，scripts/v2_build.py neck 和诊断成功（123026-activations-99a3d5）。123033-accuracy-d6a2e2 复验仍按原预算拒绝两项，返回 1。neck、FP16、FP32、C++、三种绑定通过。上述本机路径均以 reports/v2/20261225- 为前缀。各自 run.json 记录启动时 HEAD，构建任务与非性能测试可能同时运行。
- 7808856 GPU 独立套件 29 passed，报告在 reports/v2/gpu1。scripts/v2_profile.py 实际生成 ORT、torch、trtexec、Nsight 两条时间线（123115-profile-f2af94），三条外部命令均 0。TRT 提示默认流引入同步，正式对照增加非默认流。

## Phase 11 · 流水线和持续回放

1e74fe3 启动 python -m testbench_vision.evidence，122508-soak-4458a6，27,030 帧，30 FPS、容量 2、拒绝新帧、一个工作线程。早期存在其他构建、采样和验证负载。正式性能测试在持续运行退出后单独进行。V1 交接文档保留原状。

长测正常退出 0，900.997 秒完成 26,969 帧，拒绝 61 帧，处理超时 6.42%。98fe30c 运行 `python scripts/v2_benchmark.py bench` 返回 0，基线 124016-bench-43d92e。用 `--baseline reports/v2/20261225-124016-bench-43d92e` 配对复测，124256-bench-1266ef 返回 1。17 个目标里 Entropy 的 P95 配对增幅中位数 80.00%，5 个不确定，11 个通过。未变更门限。f6d58e9 的 `python scripts/v2_benchmark.py pipeline` 与 `python scripts/v2_native.py` 各返回 0，对应 124534-pipeline-f2d875 和 124654-native-f5113e。

首次报告生成与框对应核查返回 0。7e947ab 固化按 ID 比对和补采逻辑。三个附加 profiler 运行按时间为 124911-profile-78b0ba、125027-profile-fff06a、125353-profile-5382e8。前两次返回 1，分别在 7e947ab 和 aaa12f6 暴露 Nsight 同步拷贝导入乱序及退出等待。一次手动关闭仅限该实验的采集会话。4b991ba 增加子进程树超时和刷新间隔，第三次全部成功。见[剖析记录](v2_profiling.md)。

## Phase 12 · 验收与交付

18d1b99 完成第二组测试，4b991ba 再跑最后一轮。当前命令如下，数字 3 是已存在的本机记录，重跑时用新目录。前五条使用 .venv，之后点入 GPU 脚本。所有命令退出 0。

```powershell
python scripts/run_tests.py --out reports/v2/cpu3
python -m pytest vision_tests -q --config configs/yolox.yaml --results reports/v2/cpu3/vision.json --failure-dir reports/v2/cpu3/vision-failures
python -m pytest cpp_tests -q --results reports/v2/cpu3/cpp.json --failure-dir reports/v2/cpu3/cpp-failures
python -m pytest tests/model -q -m "performance or regression" --timing-gate --results reports/v2/cpu3/timing.json --failure-dir reports/v2/cpu3/timing-failures
python -m pip check
. ./scripts/gpu-env.ps1
& $py -m pip check
& $py -m pytest v2_tests -q --config configs/yolox.yaml --results reports/v2/gpu3/results.json --failure-dir reports/v2/gpu3/failures --html=reports/v2/gpu3/tests.html --self-contained-html --junitxml=reports/v2/gpu3/tests.xml
& (Join-Path (Split-Path $cm) ctest.exe) --test-dir build/v2 -C Debug --output-on-failure
& (Join-Path (Split-Path $cm) ctest.exe) --test-dir build/v2 -C Release --output-on-failure
```

EON 144、CPU 视觉 17、ORT C++ 4、V2 36 项各自通过。额外严格计时子集 10 通过，CPU EON 包覆盖 97.71% 行、93.81% 分支。Windows Debug/Release CTest 各 1/1，WSL2 队列 CTest 1/1。README 的 C++ 双槽示例实际写出 200 帧，`cli-bb556f3eae56444f9f9aec4f9cfec82e`。`ruff check` 与 `ruff format --check` 覆盖 conftest.py、src、tests、vision_tests、cpp_tests、v2_tests、scripts，66 个文件全部通过。

22c249f 归档 [EXP11–23 与 20 项验收](v2_experimental_results.md)、三份证据包、五张图、双语复现与[岗位材料](v2_resume.md)。压缩包逐件校验，核对两组 HTML/XML/JSON、102 组稳态性能测量、15 组原生精度对照、20 组回放与 26 行质量统计。包含拒绝记录。Git 保留 V1 分支、冻结制品和交接改动。未修改驱动、未推送。后续依[学习路线](v2_learning_plan.md)复现实验，优先在隔离负载上复核 Python FP16 长尾。Docker、远程 CI、完整 Linux GPU、TSan、相机及驱动故障恢复没有验收结论。
