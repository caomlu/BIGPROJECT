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

在项目根目录打开 Git Bash。若已使用本机的 `.venv`，只需激活环境。新环境可按下面的命令安装本次实验使用的版本（Windows、Python 3.13、CPU）。

```bash
python -m venv .venv
source .venv/Scripts/activate
python -m pip install torch==2.8.0 torchvision==0.23.0 pillow==13.0.0 numpy==2.6.0 matplotlib==3.11.2 scikit-learn==1.10.0
```

确认 `data/splits.csv` 和其中指向的图片存在后运行

```bash
python backend/train.py --exp all
python backend/evaluate.py --exp all
```

也可单独运行一组。将下方的 `exp1_baseline` 换为表中任一实验名即可。

```bash
python backend/train.py --exp exp1_baseline
python backend/evaluate.py --exp exp1_baseline
```

| 实验名 | 模型及训练范围 | 训练增强 | 学习率 |
| --- | --- | --- | ---: |
| exp1_baseline | 三层卷积 CNN，全部参数 | 关 | 0.001 |
| exp2_transfer | MobileNetV2，末端卷积块和新分类头 | 关 | 0.001 |
| exp3_augment | 与基线相同的 CNN | 开 | 0.001 |
| exp4_lr | 与基线相同的 CNN | 关 | 0.0003 |

四组使用相同的样本顺序和划分、随机种子 42、96 × 96 RGB 输入、ImageNet 均值和标准差、交叉熵、AdamW（权重衰减 0.0001）、批量 64 和 10 轮训练。每轮记录按样本加权的损失和准确率。选择验证准确率最高的权重，平局时取验证损失较低者。训练过程不读取测试图片。

迁移组首次训练时由 torchvision 获取 MobileNetV2 的 `IMAGENET1K_V2` 权重，缓存于 `models/hub/checkpoints/`。冻结部分的批归一化统计量保持固定。迁移组同时更换网络结构和初始化方式，比较的是整套迁移方案。增强组和学习率组各自只更改基线的一项设置。

## 测试与结果

评估脚本从 `models/<实验名>.pt` 重新加载最优权重，并核对划分索引摘要和标签顺序。按三类等权计算宏平均 Precision、Recall 和 F1。混淆矩阵行是真实类别，列是预测类别。

默认使用 CPU、6 个 PyTorch 计算线程。以 batch 1 预热 20 次后，逐张计时并在全部 372 张测试图片上取均值。计时仅覆盖前向推理，排除解码、变换、传输和类别选择。机器负载会影响耗时。若使用支持 CUDA 的 PyTorch，可在训练和评估命令中同时指定 `--device cuda`。

- [全部实验汇总](experiments/results_summary.csv)中的分类指标为 0 到 1 的小数，单张推理时间单位为毫秒。
- `experiments/<实验名>_history.csv` 和 `*_curves.png` 记录训练及验证曲线。
- `experiments/<实验名>_predictions.csv` 和 `*_confusion_matrix.png` 记录逐图预测、耗时和混淆矩阵。
- 重新训练后请重新运行对应评估。完整横向比较使用 `--exp all`，以便统一计时环境。
- [离线加载示例](models/README.md)说明如何读取最佳权重和类别映射。

## 运行方式

待补充启动命令和操作说明。
