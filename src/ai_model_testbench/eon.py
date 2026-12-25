"""负责 EON 时间序列数据的处理及异常检测结果的计算"""

import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score, average_precision_score
from ai_model_testbench.io_utils import DATA, SHA, verify


def validate(df: pd.DataFrame) -> None:
    """接下来几个 API 非常常用：
    API	返回结果
    pd.api.types.is_datetime64_any_dtype(t)	是否为 datetime64 类日期时间类型
    t.isna()	每个元素是否缺失的布尔 Series（nan 或 None）
    t.duplicated()	每个元素是否为重复值的布尔 Series
    .any()	是否至少存在一个 True
    .equals(other)	两个 Series 的索引和元素等是否一致
    例如：
    t = pd.Series([1, 2, 2, None])
    t.isna().tolist()
    # [False, False, False, True]
    t.isna().any()
    # True
    t.duplicated().tolist()
    # [False, False, True, False]

    最终 expected 是一个 Python 列表：[
        "Timestamp",
        "A", "Anomaly_A",
        "B", "Anomaly_B",
        "C", "Anomaly_C",
        "D", "Anomaly_D",
        "E", "Anomaly_E",
        "F", "Anomaly_F",
        "G", "Anomaly_G",
        "H", "Anomaly_H",
        "I", "Anomaly_I",
        "J", "Anomaly_J"
    ]
    """
    expected = [
        "Timestamp",
        *[s for k in "ABCDEFGHIJ" for s in (k, f"Anomaly_{k}")],
    ]  # Python 的 for 循环本身就能够给变量赋值，不需要提前声明变量。
    # 整个推导式返回["A", "Anomaly_A", "B", "Anomaly_B", ..., "J", "Anomaly_J"]
    # 外层的 * 是解包操作：columns = ["A", "Anomaly_A"]
    if list(df) != expected:
        raise ValueError("schema mismatch")
    t = df.Timestamp
    if not pd.api.types.is_datetime64_any_dtype(t) or t.isna().any():
        raise ValueError("timestamp type")
    if t.duplicated().any():
        raise ValueError("duplicate timestamp")
    if not t.equals(pd.Series(pd.date_range("2023-02-01", periods=8544, freq="15min"))):
        # pd.date_range() 则是生成连续时间序列的函数：
        raise ValueError("timestamp grid or order")
    if not all(pd.api.types.is_numeric_dtype(d) for d in df.dtypes.iloc[1:]):
        # iloc 根据整数位置选择 DataFrame 中的数据，基本语法为：df.iloc[行位置, 列位置]
        # df.iloc[:, 2::2]  # 所有行，第 2、4、6、8... 列
        # df.iloc[:2688]    # 前 2688 行
        # df.iloc[0, 1]     # 第 0 行、第 1 列的单个值
        # df.iloc[:, 1:]    # 所有行，除了第一列
        raise ValueError("non-numeric column")
    if not np.isfinite(df.iloc[:, 1:].to_numpy()).all():
        raise ValueError("nonfinite data")
    if (df.A < 0).any():
        raise ValueError("KPI A outside nonnegative policy")
    labels = df.iloc[:, 2::2]
    if not labels.isin([-1, 0, 1]).all().all() or labels.iloc[:2688].any().any():
        raise ValueError("label range or training contamination")


def load() -> pd.DataFrame:
    verify(DATA, SHA)  # SHA256 文件完整性校验
    frame = pd.read_csv(
        DATA, parse_dates=["Timestamp"]
    )  # data是	CSV 文件路径，	将 Timestamp 列解析为日期时间类型
    validate(
        frame
    )  # CSV 文件读取成功不意味着数据就一定可以用于模型测试，.1 Schema 校验 ，2 时间戳校验，3 数值与标签校验
    return frame


# parse_dates=["Timestamp"] 的意思不是让某个变量等于 Timestamp，而是告诉 Pandas：请把名为 Timestamp 的列解析为日期时间类型。
""""为什么 parse_dates=["Timestamp"]？
frame = pd.read_csv(DATA, parse_dates=["Timestamp"])

首先，CSV 本质上是文本文件。
Timestamp,A,Anomaly_A
2023-02-01 00:00:00,12.5,0
2023-02-01 00:15:00,13.2,0

如果直接读取：
df = pd.read_csv(DATA)

Pandas 通常会将 Timestamp 列中的日期当作普通字符串。
type(df["Timestamp"].iloc[0])# str

如果指定：
df = pd.read_csv(DATA, parse_dates=["Timestamp"])

Pandas 会尝试将这一列解析为日期时间对象。
type(df["Timestamp"].iloc[0])# pandas.Timestamp

两者的区别"""


def split(df: pd.DataFrame) -> tuple:
    """
    Fit 训练集	学习神经网络权重、计算标准化参数
    Calibration 校准集	确定异常检测阈值
    Test 测试集	评估最终模型的实际表现"""
    parts = (df.iloc[:2016], df.iloc[2016:2688], df.iloc[5664:])
    # fit行数 2016，cal行数 672，test行数 2880
    check_split(*parts)  # 使用参数解包
    return parts


# 检查数据泄漏
def check_split(fit: pd.DataFrame, cal: pd.DataFrame, test: pd.DataFrame) -> None:
    if not (
        fit.Timestamp.max()
        < cal.Timestamp.min()
        <= cal.Timestamp.max()
        < pd.Timestamp("2023-03-01")
        and test.Timestamp.min() >= pd.Timestamp("2023-04-01")
    ):
        raise ValueError("split leakage")


# 标准化 Standardization
# k：KPI名称，本项目为 "A"。
def scaler(fit: pd.DataFrame, k: str) -> dict:
    return dict(mean=float(fit[k].mean()), std=float(fit[k].std(ddof=0)))


# 项目为什么只使用 fit 计算标准化参数？ 因为后续校准集和测试集必须使用训练阶段已经固定的均值和标准差，不能用测试数据重新拟合。


# 滑动窗口 Sliding Window,将一段连续的历史数据作为一个模型输入。
def windows(series: np.ndarray, meta: dict) -> np.ndarray:
    """series 是一个 NumPy 的一维数组，即 np.ndarray
        meta 是一个嵌套字典，简化后的结构如下：
        meta = {
        "mean": 1.0,
        "std": 2.0,
        "training": {"window": 96}}

    series.ndim	维度数量	series.shape
    """
    w = meta["training"]["window"]
    if series.ndim != 1 or len(series) < w or not np.isfinite(series).all():
        raise ValueError("invalid series")
    a = ((series - meta["mean"]) / meta["std"]).astype("float32")
    return np.lib.stride_tricks.sliding_window_view(a, w)[:, None, :].copy()


# x[:, None, :]表示在中间插入一个新维度。
# .copy() 创建独立的数组副本，避免直接使用共享底层存储的滑动窗口视图，并为下游处理提供连续、可写的数组。
"""
- a：需要处理的原始数组。
- w：每个窗口包含多少个元素。
- 返回值：一个 np.ndarray 类型的滑动窗口视图。
原始数组： 0  1  2  3  4  5

窗口 0：  [0  1  2  3]
窗口 1：     [1  2  3  4]
窗口 2：        [2  3  4  5]
得到加入说是b = np.array([
    [0, 1, 2, 3],
    [1, 2, 3, 4],
    [2, 3, 4, 5]
])
b.shape
# (3, 4)
"""


def scores(x: np.ndarray, out: np.ndarray) -> np.ndarray:
    return np.square(x[:, 0, -1] - out[:, 0, -1])


# 计算最后一个时间点的误差,异常分数越大，说明真实值偏离模型学习到的正常规律越严重
"""
x[:, 0, -1] 的三个索引分别表示：
索引	含义
:	选择所有样本
0	选择第 0 个通道
-1	选择该窗口最后一个元素"""


def metrics(y: np.ndarray, score: np.ndarray, threshold: float) -> dict:
    p = score > threshold  ##例 array([False, True, True, True])
    return dict(
        n=len(y),
        positives=int(y.sum()),
        precision=float(precision_score(y, p, zero_division=0)),
        recall=float(recall_score(y, p, zero_division=0)),
        f1=float(f1_score(y, p, zero_division=0)),
        ap=float(average_precision_score(y, score)),
        fpr=float(p[y == 0].mean()),  # p[y == 0].mean()叫布尔索引（Boolean Indexing）。
    )  # np.array([False, True]).mean()结果是 0.5


"""
指标	含义
Precision（精确率）	预测异常的样本中，多少是真异常
Recall（召回率）	真实异常中，多少被检测出来
F1（F1 分数）	Precision 与 Recall 的调和平均
AP（平均精确率）	根据连续异常分数的排序评估检测能力
FPR（误报率）	真实正常样本中，多少被错误报告为异常"""


"""布尔索引：其实就是根据条件筛选
先完全忘掉你的项目。

假设有一个数组：
a = np.array([10, 20, 30, 40])

正常情况下，我们使用整数索引取值：
a[0]  # 10a[2]  # 30

NumPy 还允许使用布尔数组作为索引：
a[[True, False, True, False]]

执行结果：
array([10, 30])

对应关系如下：
原始数据	10	20	30	40
布尔索引	True	False	True	False
保留？	是	否	是	否
True 就保留对应位置的元素，False 就不要。

这便是布尔索引（Boolean Indexing）。"""
