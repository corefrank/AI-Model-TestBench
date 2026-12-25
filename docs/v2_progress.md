# V2 开发记录

## Phase 7 · 2026-12-25
从 main/v1.0 148e887 建 v2-dev。保留本机未提交交接，移入 d00714d 的窗口检查。原 CPU 环境不动。reports/v2/audit 保存硬件、安装、参考源码获取与失败记录。三种交错顺序旧版均失败（pytest vision_tests/test_interleave.py --config configs/yolox.yaml，exit 1），每帧单独携带比例后 vision_tests 17 passed（exit 0）。新 GPU 环境矩阵乘法与 Builder 成功。详情见环境、源码调研。
