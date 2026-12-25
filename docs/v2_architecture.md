# V2 调用链与所有权

```text
configs + verified Nano ── export ── ONNX ── optional QDQ ── local plan
COCO → Frame → Backend.infer → predictions → decode / NMS → COCOeval
       │       CPU torch / ORT · CUDA torch / ORT · TensorRT
       └────── C++ Frame → bounded jobs → Slot per worker → future → CSV
pytest + validation + benchmark + profiler → per-run evidence → report
```

1. CPU 的 EON 训练、推理、门禁和单线程选择继续走原包。V2 的 `runtime.Target` 将 backend、device、precision、binding 分开。模型由 `VisionRegistry` 校验，固定 BGR、FP32、B1、images [1,3,416,416] 和 predictions [1,3549,85]。C++ 与 Python 保留各自的前后处理，用实测比较约束重复实现。CPU torch/ORT 复用原工厂。GPU 测试单列目录，默认 CI 仅运行 CPU 和无 SDK 的队列测试。
2. `ObjectDetectionTask.preprocess` 的 Frame 继承命名字典，只把 images 交给后端，原始尺寸和 ratio 是每次调用独有的属性。右下填充 114，左上无偏移，分数为目标概率乘最大类别概率，严格大于 0.1，类别无关 NMS 0.45。旧版在 task 上保存最后一次比例，交错时可把 8 像素宽放大为 16。三条故障先失败再通过。几何元数据跟随 Frame，传输中若手工变成普通 dict 会丢失上下文。
3. Python host 入口 `Backend.infer` 统一检查名称、形状、类型、有限性，run 执行具体后端。GPU 使用当前流。TRT 和 ORT reuse 的 enqueue 借用 x/y，交给调用方同步并在下次覆盖前消费。普通 run 返回独立主机结果。session、上下文和流都只供所属线程使用。调用方不可自己替换已绑定的缓冲。
4. `engine_file` 先核对基图与 QDQ，再按 SHA、版本、GPU UUID/SM、驱动、Runtime、精度、静态 shape、工作区及 TF32 建键。模型或条件变动生成新路径，缓存损坏明确报错。`verified_engine` 核验字节。C++ 同样先检查外部可信摘要再反序列化。清单不带签名，整套来源必须可信。变更构建算法需同时升级 builder 字段。每台机器单独构建，不把 plan 纳入 Git。
5. C++ 主线程负责解码和预处理。`Workers<Job,Result>` 用谓词条件变量保护 deque，阻塞上限 5 秒或拒绝新任务。每个 worker 独占 context、非阻塞流、四个事件及两对缓冲，模型对象早于线程创建且晚于线程释放。一个任务在槽内依次 H2D、enqueueV3、D2H、等待完成、解码，双槽跨帧重叠。主线程按提交顺序写结果，pending 最多 capacity + workers + 1。输出含帧 ID，拒绝也占输入序号。队列入口深度含刚入队任务。关闭默认排空，close(true) 对等待任务置异常，已执行任务结束后 join。协作式超时不能强杀挂起的 CUDA 调用，外部 native 监控另设进程超时。
6. `evidence.native` 启动一个常驻进程，全程采样。应用层支持 `image:路径`、逐行图像列表和 `video:路径`。读取不到指定数量即报错。可控压力延迟只在 stress 组使用。不提供摄像头、网络传输或在线服务。
7. 原 V1 在回归判定前丢失超限样本，改为判定前交给 record。默认 pytest 生成 UUID 子目录，run_tests.py 独立放置失败包与覆盖率，run_experiments.py 在每个原始结果目录下隔离。V1 生成与基线冻结方式未变。手动指定输出时选择新目录。
