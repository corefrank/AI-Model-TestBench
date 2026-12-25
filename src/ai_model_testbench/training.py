import logging
import numpy as np
import torch
from .registry import Autoencoder, Registry
from . import eon


def train(cfg: dict) -> None:
    t = cfg["training"]
    torch.manual_seed(t["seed"])
    torch.set_num_threads(1)  # num_threads：CPU 算子内部并行计算使用的线程数，必须传入
    torch.use_deterministic_algorithms(
        True
    )  # 确定性算法指的是在相同软硬件环境下，相同输入能够得到相同输出的算法。
    # 三行代码提高可复现性，并不能保证不同硬件、PyTorch 版本或 CPU/GPU 环境下的结果完全一致
    fit, cal, _ = eon.split(eon.load())  # Fitting set，训练集；	Calibration set，校准集
    k = t["kpi"]  # kpi
    params = eon.scaler(fit, k)
    # 标准化参数只能根据训练集计算，随后所有数据集统一使用这组参数进行标准化，避免引入校准集或测试集的信息。
    # 将数据转换为 Tensor
    x, c = [
        torch.from_numpy(
            eon.windows(frame[k].to_numpy(), dict(training=t, **params))
        )  # **params 表示对字典进行解包
        for frame in (
            fit,
            cal,
        )  # (fit, cal) 没有将两张表拼接起来，也没有生成新的二维数组，只是将两个对象放入一个元组中。
    ]  # eon.windows() 的第二个参数 meta 需要同时获得窗口长度、均值和标准差

    """下面是模型训练与参数更新，上面完成了数据准备，得到了两个 Tensor
    x.shape  # (1921, 1, 96)，训练集
    c.shape  # (577, 1, 96)，校准集"""
    net = Autoencoder(t["window"])
    opt = torch.optim.Adam(net.parameters(), lr=t["lr"])  # Optimizer（优化器）
    for epoch in range(t["epochs"]):
        total = 0.0
        for batch in x[torch.randperm(len(x))].split(t["batch"]):
            opt.zero_grad()
            err = (net(batch) - batch).square()
            loss = err.mean() + err[:, :, -8:].mean()
            """为什么单独计算最后八个点的损失？
            因为异常检测不仅需要模型学习正常 KPI 的整体变化规律，还需要模型重点重构被遮盖的尾部数据。

            如果只计算全窗口平均误差，最后八个点的误差容易被前面大量时间点的误差稀释。

            值得注意的是，虽然两个损失项的系数都是 1，但由于计算平均值的分母不同，最后 8 个时间点中每个点的平方误差权重实际上是前 88 个点的 13 倍。
            {1/96+1/8}{1/96}=13
            设计思想： 保留全局重构能力，同时通过额外的尾部损失，引导模型重点学习被遮盖区域的正常数据重构。

            这是由源码得到的设计解释；至于这种损失函数是否优于普通 MSE，需要通过消融实验验证。"""
            loss.backward()
            opt.step()  # 更新模型权重和偏置,模型不是通过 forward() 学习的，也不是通过 backward() 直接修改权重的。真正执行参数更新的是优化器的 step()
            total += loss.item() * len(batch)
            # loss.item()将仅包含一个元素的 Tensor 转换为普通 Python 数值
            # 例如：loss = torch.tensor(0.25) -> loss.item()  结果# 0.25，Python float
        logging.info("epoch=%d loss=%.7f", epoch + 1, total / len(x))
    with torch.inference_mode():
        scores = eon.scores(c.numpy(), net.eval()(c).numpy())
    # net.eval()返回的是模型自身，即 net；所以net.eval()(c)这是一个连续调用表达式，拆解如下：
    # net.eval()
    # prediction = net(c)
    params["threshold"] = float(np.quantile(scores, t["quantile"]))  # Quantile 是分位数的意思。
    logging.info("fit_windows=%d cal_windows=%d parameters=%s", len(x), len(c), params)
    Registry(cfg).save(net, params)  # Registry方法负责接收训练成果，并进行持久化存储
