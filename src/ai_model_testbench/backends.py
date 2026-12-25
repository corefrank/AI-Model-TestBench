# 统一推理后端，输入校验 → 执行推理 → 输出校验
# 设计原理： 将不同推理引擎的实现差异封装在 Backend 内部，使上层测试逻辑不必依赖具体的推理引擎。
from abc import ABC, abstractmethod
from typing import Self
import numpy as np
import torch
import onnxruntime as ort
from .registry import Registry

TensorDict = dict[
    str, np.ndarray
]  # 给TensorDict 定义一种数据类型规格，Python 允许将类型对象赋值给变量
"""这是一个类型别名（Type Alias），类型别名本质上是给一个类型起了一个更方便使用的名字，表示：
- 容器是 dict 字典。
- 键是 str 字符串。
- 值是 np.ndarray 数组。"""


# 张量名称、类型与维数校验
def check(tensors: TensorDict, specs: dict, dims: dict) -> None:
    """specs来自registry.py，表示预期张量规格"""
    if tensors.keys() != specs.keys():
        # dict.keys()是字典的方法，无需参数，返回 dict_keys 视图对象，支持类似集合的比较。
        # 这里只比较键，不比较值，也不要求键的排列顺序相同。
        raise ValueError(f"tensor names: expected {list(specs)}, got {list(tensors)}")
    for name, array in tensors.items():  # 检查数据类型
        spec = specs[name]
        if not isinstance(array, np.ndarray) or array.dtype != np.dtype(spec["dtype"]):
            raise TypeError(f"{name} dtype expected {spec['dtype']}")
        shape = spec["shape"]  # 检查维数
        if array.ndim != len(shape):
            raise ValueError(f"{name} rank")
        for dim, size in zip(shape, array.shape):  # 动态维度与形状校验
            expected = dims.setdefault(dim, size) if isinstance(dim, str) else dim
            """dictionary.setdefault(key, default=None)
            - 如果 key 已存在，返回原来的值。
            - 如果 key 不存在，将 key: default 插入字典并返回 default。
            如果是字符串维度，就记录或读取该维度的实际大小；如果是整数维度，就直接使用规定的大小。"""
            if not size or expected not in (None, size):
                raise ValueError(f"{name} shape {array.shape} != {shape}")
        if not np.isfinite(array).all():  # 有限数值
            raise ValueError(f"nonfinite tensor {name}")


class Backend(ABC):
    # ABC（Abstract Base Class，抽象基类,class Backend(ABC) 表示 Backend 继承 ABC。
    # 抽象基类主要用于定义一套公共接口和公共逻辑，并通过抽象方法要求子类实现特定功能。
    session = None  # session保存加载后的模型或推理会话
    device = "cpu"

    def __init__(self, registry: Registry, threads: int = 1):
        self.reg = registry
        self.threads = threads
        meta = registry.metadata()
        self.inputs = meta["inputs"]
        self.outputs = meta["outputs"]

    # 上下文管理器与资源生命周期
    def __enter__(self) -> Self:
        self.load()
        return self

    def __exit__(
        self, *args
    ) -> None:  # *args 用于接收数量不定的位置参数，并将它们保存为一个 tuple。
        self.close()

    def close(self) -> None:
        """
        假设加载模型后self.session = model
        执行 close() 后：self.session = None
        意味着后端实例不再持有原模型对象的引用。在没有其他引用的情况下，该对象便可以被回收。
        设计目的： 使用 with 自动管理模型的加载与释放，避免每个调用者手动管理推理资源。"""
        self.session = None

    # 元数据接口与模型预热
    def input_metadata(self) -> dict:
        return self.inputs

    def output_metadata(self) -> dict:
        return self.outputs

    def warmup(self, x: TensorDict, count: int) -> None:  # warmup() 模型预热
        for _ in range(count):
            self.infer(x)  # 表示重复执行count次推理，但不保存推理结果
            """为什么需要预热？
            因为第一次推理可能涉及运行时初始化、内存分配、缓存建立等额外开销。如果直接进行性能测试，可能无法准确反映稳定运行时的推理性能。

            具体预热效果取决于推理引擎和运行环境，并非每个模型都需要相同的预热次数。"""

    # 统一推理流程（本节核心）
    def infer(self, x: TensorDict) -> TensorDict:
        if self.session is None:  # 判断模型是否已经加载
            raise RuntimeError("inactive backend")
        dims = {}
        check(x, self.inputs, dims)
        y = self.run(x)  # infer() 就是模板方法，self.run(x) — 可替换步骤
        # 比如在PyTorchBackend就换成调用 PyTorch 模型；在ONNXRuntimeBackend调用 ONNX 会话
        check(y, self.outputs, dims)
        return y

    @abstractmethod  # @abstractmethod 是 abc 模块提供的装饰器，用于声明抽象方法。
    def load(self) -> None:
        ...
        # 父类只规定两个方法的职责，而不决定如何实现。
        # 什么时候使用 @abstractmethod？
        # 当你知道所有子类都必须具备某项功能，但是不同子类需要采用不同实现方式时。

    @abstractmethod
    def run(self, x: TensorDict) -> TensorDict:
        ...  # ...放在第二行或者后面是等价的，... 是 Python 内置对象 Ellipsis 的字面量写法。在这里被用作占位表达式。
        # 在这里也可以使用 pass：

    """infer() 和 run() 为什么分开？
这是项目中很重要的软件设计。
infer()	run()
定义完整推理流程	执行具体引擎的推理
所有后端共享	不同后端分别实现
负责输入和输出校验	负责调用 PyTorch 或 ONNX Runtime
上层正常调用的入口	被 infer() 内部调用"""


class PyTorchBackend(Backend):
    provider = "torch.cpu"  # provider = "torch.cpu" 是类属性，用于标识当前推理后端，后续会被记录到测试结果中。

    def load(self) -> None:
        torch.set_num_threads(self.threads)
        self.session = self.reg.model()
        # self.session 最终引用的是一个已经加载权重、处于评估模式的 Autoencoder 模型实例。

    # 表示每次执行 run() 方法时，都在推理模式下运行
    @torch.inference_mode()  # torch.inference_mode(mode=True) 可以作为装饰器或上下文管理器with使用，关闭梯度记录，并减少部分与自动求导有关的额外开销
    def run(self, x: TensorDict) -> TensorDict:
        # self.session =self.reg.model() 返回的是已经加载权重的 Autoencoder 模型实例。
        # 所以out = self.session(tensor)也就是让模型执行一次前向传播。
        out = self.session(
            *(torch.from_numpy(x[k] if x[k].flags.writeable else x[k].copy()) for k in self.inputs)
        )
        # 直接遍历字典，取得的是字典的键。所以k = "kpi"
        """
        array.flags	ndarray 属性，记录数组的内存相关信息
        array.flags.writeable	布尔属性，表示数组是否允许写入
        array.copy()	ndarray 方法，创建独立的数组副本，默认按 C 顺序复制
       
        PyTorch 不支持安全地写入由只读 NumPy 数组共享内存创建的 Tensor，因此这里遇到只读数组时先创建副本。
        - 如果原数组允许写入：直接使用原数组。
        - 如果原数组不允许写入：复制一份再转换。
        设计目的： 在兼顾安全性的前提下，尽可能减少内存复制。
        
        * 表示将可迭代对象中的元素展开为位置参数。

        由于当前 EON 模型只有一个输入，所以实际上相当于：
        out = self.session(torch.from_numpy(x["kpi"]))
        """
        """3. 三个容易混淆的 API
        API	作用
        model.eval()	切换模型的评估行为，例如关闭 Dropout
        torch.no_grad()	禁止记录梯度
        torch.inference_mode()	禁止记录梯度，并进一步减少部分自动求导相关开销"""
        # 1. 如果模型直接返回字典
        if isinstance(out, dict):
            return {k: v.numpy() for k, v in out.items()}  # TensorDict = dict[str, np.ndarray]
        # 相当于将模型输出转换为 TensorDict

        # 2. 如果模型返回 Tensor
        values = (out,) if isinstance(out, torch.Tensor) else out
        # 3. 给输出 Tensor 添加名称
        return dict(zip(self.outputs, (v.numpy() for v in values), strict=True))


class ONNXRuntimeBackend(Backend):
    provider = "CPUExecutionProvider"

    # 配置推理引擎
    def options(self) -> ort.SessionOptions:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self.threads  # 算子内部并行）
        opts.inter_op_num_threads = 1  # （算子间并行）
        return opts

    def load(self) -> None:
        if self.provider not in ort.get_available_providers():  # 检查 CPUExecutionProvider 是否可用
            raise RuntimeError(f"unavailable provider: {self.provider}")
        session = ort.InferenceSession(  # 加载 ONNX 模型
            str(self.reg.path("ort")), self.options(), providers=[self.provider]
        )
        session.disable_fallback()  # . 禁止自动回退
        if session.get_providers() != [self.provider]:
            raise RuntimeError("provider mismatch")
        for (
            nodes,
            specs,
        ) in [  # nodes：实际模型规格，specs：项目预期规格，specification（规格）的缩写
            (session.get_inputs(), self.inputs),
            (session.get_outputs(), self.outputs),
        ]:
            actual = {
                n.name: dict(
                    shape=n.shape,
                    dtype={"tensor(float)": "float32", "tensor(int64)": "int64"}.get(
                        n.type, n.type
                    ),  # get() 是字典的方法，调用格式为dictionary.get(key, default=None)如果键存在，就返回对应的值；如果不存在，就返回指定的默认值。
                )
                for n in nodes
            }
            if actual != specs:
                raise ValueError(f"graph metadata mismatch {actual} != {specs}")
        self.session = session

    def run(self, x: TensorDict) -> TensorDict:  # 使用 ONNX Runtime 执行推理，并整理输出结果。
        return dict(zip(self.outputs, self.session.run(list(self.outputs), x), strict=True))


# run() 是 ONNX Runtime 的 InferenceSession 类提供的方法，


def backend(name: str, reg: Registry, threads: int = 1) -> Backend:
    # 根据指定的名称，创建对应的推理后端实例。
    kinds = {"torch": PyTorchBackend, "ort": ONNXRuntimeBackend}
    if name not in kinds or reg.cfg["device"] != "cpu" or threads < 1:
        raise ValueError("unsupported backend/device/threads")
    return kinds[name](reg, threads)
