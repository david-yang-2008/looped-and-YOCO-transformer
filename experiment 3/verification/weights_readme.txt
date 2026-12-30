任务三 · 18 份第 5000 步模型权重。每个文件含 config、step、model。
用对应的 model.py、replay.py 载入。将工作目录切到 code 后执行以下 Python 示例。

from model import Model
import torch
obj = torch.load('../runs/WS_s9/weights.pt', map_location='cpu', weights_only=True)
assert obj['step'] == 5000
model = Model(obj['config']['arm'])
model.load_state_dict(obj['model'], strict=True)
model.eval()

sha256.csv 列出实验全套原始文件，其他文件见另附的结果包。
