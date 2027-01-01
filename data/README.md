# 数据集说明

在项目根目录执行 `python backend/data_preprocess.py`。数据来源、下载地址和许可见[项目说明](../README.md#数据准备)。

- `raw/` 保存官方的 `rps.zip` 与 `rps-test-set.zip`。
- `images/` 按原始压缩包内的相对路径保存 PNG，保留 300 × 300 分辨率。目录名仅表明原始来源。
- `splits.csv` 为 UTF-8 索引，每行一张去重后的原图。请以 `split` 列为准，避免重新随机划分。上述文件由脚本生成，均由 Git 忽略。

| 列名 | 含义 |
| --- | --- |
| `path` | 相对项目根目录的 PNG 路径 |
| `label`、`label_id` | 与 TFDS 一致，rock 石头为 0，paper 布为 1，scissors 剪刀为 2 |
| `split` | train、val 或 test |
| `sequence` | 原始包名、类别和去掉末尾帧编号的文件名前缀 |
| `rgb_sha256` | 解码为 RGB 后的像素字节摘要 |

从项目根目录读取一张训练图片的示例

```python
import csv
from PIL import Image
from backend.data_preprocess import augment

with open("data/splits.csv", encoding="utf-8", newline="") as f:
    row = next(r for r in csv.DictReader(f) if r["split"] == "train")
with Image.open(row["path"]) as source:
    image = augment(source.convert("RGB"))
label_id = int(row["label_id"])
```

训练时按需增强，水平翻转概率为 50%，旋转范围为 ±18°，缩放倍数为 0.85–1.10，亮度系数为 0.78–1.18。验证和测试使用原图。预览图用固定随机种子生成，不写入数据索引。
