# 模型权重说明

在仓库根目录按[训练说明](../README.md#训练与权重获取)运行 `python backend/train.py --exp all`，本目录将生成四个以实验名命名的 `.pt` 文件。权重和预训练缓存由 Git 忽略，其他机器需要复制相应文件或重新训练。

每个文件包含模型参数、网络结构名、类别顺序、输入尺寸、归一化参数、最佳轮次、训练配置与数据索引摘要。加载时无需原始数据集或联网下载预训练权重。

在项目根目录使用以下示例。将 `image` 设为 PIL 图片即可预测，模型和预处理只需加载一次。

```python
import torch
from backend.model import load_checkpoint

model, transform, info = load_checkpoint("models/exp3_augment.pt")

@torch.inference_mode()
def predict(image):
    x = transform(image.convert("RGB")).unsqueeze(0)
    probs = model(x).softmax(dim=1)[0]
    index = probs.argmax().item()
    return info["classes"][index], probs[index].item()
```

输出顺序为 `rock`（石头）、`paper`（布）、`scissors`（剪刀）。OpenCV 摄像头帧应先从 BGR 转为 RGB，再转为 PIL 图片。
