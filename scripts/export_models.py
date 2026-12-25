from ai_model_testbench.cli import config
from ai_model_testbench.registry import Registry

if __name__ == "__main__":
    reg = Registry(config())
    reg.export()
    print(reg.metadata())
# 只做三件事：读取配置、创建 Registry、加载已经训练好的模型并导出 ONNX。
