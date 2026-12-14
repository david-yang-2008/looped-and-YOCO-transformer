"""标准 Transformer。A 到 H 各执行一次，共 8 层独立权重、8 份 KV。"""

from models import LanguageModel


class StandardTransformer(LanguageModel):
    mode = "standard"


if __name__ == "__main__":
    from train import run
    run(StandardTransformer)
