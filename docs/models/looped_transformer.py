"""循环 Transformer。ABCD 重复两轮，共享权重，按调用深度保留 8 份 KV。"""

from models import LanguageModel


class LoopedTransformer(LanguageModel):
    mode = "loop"


if __name__ == "__main__":
    from train import run
    run(LoopedTransformer)
