"""循环 Transformer + YOCO 式 KV 共享。两轮增益分开，第二轮全读首轮 D 的 KV。"""

from models import LanguageModel


class LoopedYOCO(LanguageModel):
    mode = "yoco"


if __name__ == "__main__":
    from train import run
    run(LoopedYOCO)
