from ai_model_testbench.cli import config
from ai_model_testbench.registry import Registry

if __name__ == "__main__":
    reg = Registry(config())
    reg.export()
    print(reg.metadata())
