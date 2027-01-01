# 基于手势识别的石头剪刀布互动游戏

本项目计划通过摄像头识别石头、剪刀、布三种手势，与电脑进行互动游戏，并记录模型识别效果。

## 技术栈

- PyTorch、torchvision 用于模型训练与推理
- OpenCV 用于图像采集与处理
- Streamlit 用于交互界面
- NumPy、scikit-learn、Pandas、Matplotlib 用于数据处理与实验分析
- 使用 TensorFlow Datasets 收录的手势数据，Pillow 负责图像处理和绘图

## 目录结构

```text
backend/          后端与识别逻辑
frontend/         交互界面
data/             数据集说明及本地数据
models/           权重说明及本地权重
experiments/      实验记录与结果
docs/report.md    课程报告骨架
requirements.txt  Python 依赖
```

## 环境依赖

数据预处理使用 Python 3.11+ 和 Pillow 10.1+。单独运行这一步只需安装 Pillow。

```bash
python -m pip install "Pillow>=10.1"
```

## 数据准备

选用 [TensorFlow Datasets 的 rock_paper_scissors 3.0.0](https://www.tensorflow.org/datasets/catalog/rock_paper_scissors)。
原始数据为 Laurence Moroney 制作的 300 × 300 白底 CGI 手势图。
[作者的数据集页面](https://laurencemoroney.com/datasets.html)在 Rock Paper Scissors Dataset 一节标注
[CC BY 2.0](https://creativecommons.org/licenses/by/2.0/)。使用时请保留作者署名、来源与许可链接，注明图片改动。下方增强图对原图做了几何和亮度变换。

在仓库根目录执行

```bash
python backend/data_preprocess.py
```

脚本直接下载 [TFDS 构建器](https://github.com/tensorflow/datasets/blob/master/tensorflow_datasets/datasets/rock_paper_scissors/rock_paper_scissors_dataset_builder.py)
使用的[训练包](https://storage.googleapis.com/download.tensorflow.org/data/rps.zip)和[测试包](https://storage.googleapis.com/download.tensorflow.org/data/rps-test-set.zip)，
按 [TFDS 校验表](https://github.com/tensorflow/datasets/blob/master/tensorflow_datasets/datasets/rock_paper_scissors/checksums.tsv)核对 SHA-256。
首次下载约 220 MiB，之后复用 `data/raw/` 下的压缩包。也可以手动将两个 ZIP 原名放入该目录后离线运行。

保留官方测试集。对官方训练集按类别分组，用固定种子 42 为每类留出一整段渲染序列做验证，避免将同一序列的相邻帧随机分散到训练集和验证集。
按解码后的 RGB 像素去重，检查三组之间的路径、像素哈希和来源序列是否有交集。该检查无法排除不同序列中的相似姿势，也不能证明渲染人物身份互斥。

本次共核对 2,892 张原图，三个集合两两之间的重复路径、相同 RGB 像素和同源序列均为 0。

| 集合 | 石头 | 剪刀 | 布 | 合计 |
| --- | ---: | ---: | ---: | ---: |
| train | 720 | 720 | 720 | 2,160 |
| val | 120 | 120 | 120 | 360 |
| test | 124 | 124 | 124 | 372 |

后续按 [索引说明](data/README.md)读取 `data/splits.csv`。仅对训练图片调用 `augment`，增强示例不计入样本数。

- [训练样本增强对照图](experiments/augmented_samples.png)
- [各集合类别分布图](experiments/class_distribution.png)

## 训练

待补充训练命令和参数说明。

## 运行方式

待补充启动命令和操作说明。
