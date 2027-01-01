# 基于手势识别的石头剪刀布互动游戏

上传手势图片或开启摄像头，就能在 [Streamlit 猜拳擂台](#启动猜拳擂台)中与电脑对战。两种输入均优先使用自训关键点 MLP。原有四组图像模型可用于上传图片分类，也可配合手指姿态评分用于摄像头对战。

[从零运行](#运行方式) · [集成测试与案例截图](docs/integration.md) · [课程报告](docs/report.md) · [四组实验结果](experiments/results_summary.csv) · [数据索引说明](data/README.md) · [权重加载说明](models/README.md)

在官方 372 张测试图上，增强组 CNN 识别正确 359 张，准确率 **96.51%**。图片来自白底渲染数据集，实拍表现仍需独立验证。

## 目录说明

| 路径 | 用途 |
| --- | --- |
| `backend/data_preprocess.py` | 下载并校验数据、按序列划分、生成样本预览和类别统计 |
| `backend/experiment_data.py` | 读取同一份划分索引，检查重复与跨集合序列，提供训练样本 |
| `backend/model.py` | 浅层 CNN、MobileNetV2、实验设置、预处理及权重加载 |
| `backend/live.py` | 摄像头手部定位、背景处理、手指姿态评分与多帧确认 |
| `backend/photo.py`、`backend/train_photo.py` | 手机照片与摄像头共用的关键点特征、MLP 训练与评估 |
| `backend/train.py`、`backend/evaluate.py` | 训练选模、测试集评估及结果导出 |
| `data/` | 本地压缩包、图片和 `splits.csv`，版本库只保留说明 |
| `models/` | 本地最优权重、迁移学习缓存，版本库只保留说明 |
| `experiments/` | 数据图、四组曲线、混淆矩阵、逐轮历史、逐图预测和指标汇总 |
| `docs/report.md` | 课程报告、案例分析、参考资料及待填写的附录 |
| `frontend/` | `app.py` 负责模型选择、推理和对战，`camera.js` 采集视频帧，`hands.py` 和 `style.css` 绘制手势与页面 |
| `tests/`、`docs/cases/` | 数据与权重核验、浏览器端到端测试和实际页面截图 |

## 环境依赖

复现环境为 Windows x64、Python 3.13 和 Git Bash，默认使用 CPU。请先安装带 `py` 启动器的 Python 3.13 和 Git for Windows。首次运行需联网获取 Python 包、两份数据压缩包和 MobileNetV2 预训练参数。已有离线文件时可按下文路径放置。

项目依赖统一写在 [requirements.txt](requirements.txt)。新机器可直接复制[运行方式](#运行方式)中的整段命令。若只运行游戏，需要至少一份本项目训练的三分类权重。

## 数据准备

选用 [TensorFlow Datasets 收录的 rock_paper_scissors 3.0.0](https://www.tensorflow.org/datasets/catalog/rock_paper_scissors)。原始图像为 Laurence Moroney 制作的 300 × 300 白底 CGI 手势图。[作者页面](https://laurencemoroney.com/datasets.html)的 Rock Paper Scissors Dataset 一节标注 [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/)。使用时保留署名、来源与许可链接，注明图片改动。

```bash
python backend/data_preprocess.py
```

脚本下载 [TFDS 构建器](https://github.com/tensorflow/datasets/blob/master/tensorflow_datasets/datasets/rock_paper_scissors/rock_paper_scissors_dataset_builder.py)使用的[训练包 rps.zip](https://storage.googleapis.com/download.tensorflow.org/data/rps.zip) 和[测试包 rps-test-set.zip](https://storage.googleapis.com/download.tensorflow.org/data/rps-test-set.zip)，按 [TFDS 校验表](https://github.com/tensorflow/datasets/blob/master/tensorflow_datasets/datasets/rock_paper_scissors/checksums.tsv)核对 SHA-256。首次下载约 220 MiB。也可把两个 ZIP 原名放在 `data/raw/` 中离线处理。

输出为 `data/images/` 和 [索引说明](data/README.md)中约定的 `data/splits.csv`。已有完整图片和对应索引时可跳过这一步。官方测试集保留不变，按种子 42 从官方训练集每类留出一整段渲染序列做验证。三个集合间未发现相同路径、相同 RGB 像素或相同来源序列。

| 集合 | 石头 | 布 | 剪刀 | 合计 |
| --- | ---: | ---: | ---: | ---: |
| train | 720 | 720 | 720 | 2,160 |
| val | 120 | 120 | 120 | 360 |
| test | 124 | 124 | 124 | 372 |

查看[类别分布](experiments/class_distribution.png)和[增强样本](experiments/augmented_samples.png)。增强预览对原图做了旋转、水平翻转、缩放和亮度变换，不增加索引行数。

## 训练与权重获取

仓库不分发原始数据和 `.pt` 权重。完成数据准备后，可从头训练全部实验，也可只训练需要的一组。下列命令二选一。

```bash
# 复现全部四组
python backend/train.py --exp all

# 或者只训练本次测试表现最好的增强组
python backend/train.py --exp exp3_augment
```

| --exp 参数 | 模型及训练范围 | 训练增强 | 学习率 | 测试准确率 |
| --- | --- | --- | ---: | ---: |
| exp1_baseline | 三层卷积 CNN，全部参数 | 关闭 | 0.001 | 87.63% |
| exp2_transfer | MobileNetV2，末端卷积块和新分类头 | 关闭 | 0.001 | 88.71% |
| exp3_augment | 与基线相同的 CNN | 开启 | 0.001 | **96.51%** |
| exp4_lr | 与基线相同的 CNN | 关闭 | 0.0003 | 83.87% |

统一使用 96 × 96 RGB、ImageNet 标准化、交叉熵、AdamW、权重衰减 0.0001、批量 64、随机种子 42，训练 10 轮。验证准确率最高的权重保存为 `models/<实验名>.pt`，同分时取验证损失较低的一轮。

迁移组首次训练需要联网获取 [torchvision 的 MobileNetV2 IMAGENET1K_V2](https://docs.pytorch.org/vision/0.23/models/generated/torchvision.models.mobilenet_v2.html)。如需离线训练，可预先将[官方预训练文件](https://download.pytorch.org/models/mobilenet_v2-7ebf99e0.pth)放入 `models/hub/checkpoints/`，保留原名。它用于初始化迁移组。直接推理需要本项目训练出的三分类 `.pt` 文件。

## 运行方式

### 从空目录复现四组图像模型和照片分类器并启动游戏

在 Windows Git Bash 中进入希望存放项目的目录，执行下面的命令。已有仓库时跳过 `git clone`，进入现有仓库根目录。训练和评估会更新本地同名权重、图表和指标文件。

```bash
git clone https://github.com/caomlu/BIGPROJECT.git
cd BIGPROJECT
py -3.13 -m venv .venv
source .venv/Scripts/activate
python -m pip install -r requirements.txt
python -m pip check
python backend/data_preprocess.py
python backend/train.py --exp all
python backend/evaluate.py --exp all
python -m backend.train_photo
streamlit run frontend/app.py
```

训练脚本依据验证集表现保存 `models/exp1_baseline.pt`、`models/exp2_transfer.pt`、`models/exp3_augment.pt` 和 `models/exp4_lr.pt`。照片训练命令另生成 `models/photo_mlp.pt`，并写出[照片逐图预测](experiments/photo_mlp_predictions.csv)。Git 不追踪权重。快速体验两种输入时，将上面两处 `--exp all` 都换成 `--exp exp3_augment`，保留照片训练命令。

在后续会话中，进入仓库根目录并执行 `source .venv/Scripts/activate`，然后按下节启动即可。需要复核分类结果或重拍案例时，请参见[集成测试步骤](docs/integration.md)。

### 启动猜拳擂台

在 `models/` 下放入至少一组本项目生成的权重，例如 `exp3_augment.pt`。已有权重时可直接在仓库根目录运行，无需下载数据集。

```bash
streamlit run frontend/app.py
```

1. 在浏览器打开 [本地页面](http://localhost:8501) 或[直接进入摄像头模式](http://127.0.0.1:8501/?mode=camera)。上传模式优先选择「实拍照片 · 关键点 MLP」，摄像头默认「自训关键点 MLP」。两者共用 `models/photo_mlp.pt`。若该文件不存在，优先使用增强 CNN。选中缺失或损坏的模型时，页面会提示原因并禁用对战。
2. 上传 JPG 或 PNG（不超过 10 MB、2500 万像素），请让一只手的指尖和手腕完整入镜。MLP 模式保持图片比例，必要时尝试镜像和补边定位。未检测到手、检测到多只手或最高分低于 65% 时暂停对战。如果本地有测试集，也可点击「随机试一张示例」。
3. 也可选择「实时摄像头」，点击「开启摄像头」并允许浏览器访问。请使用 localhost、127.0.0.1 或 HTTPS。只伸一只手，露出手腕和指尖，保持手势约半秒。浏览器每 320 毫秒尝试发送一帧，处理繁忙时跳过部分帧。应用不保存摄像头图像。用完点击「关闭摄像头」。
4. 确认识别结果后点击「开始对战」。电脑随机出拳，每次点击只结算一局。对战区保留上一局的双方手势，顶部累计本次会话的胜、平、负场次。点击「清零」可重置比分。

### 摄像头识别说明

照片 MLP 和摄像头共用 Google 的 [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker/python)，首次使用时下载并校验。也可先运行 `python -m backend.live`，或把[官方模型文件](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task)放在 `models/hand_landmarker.task`。首次安装或从旧版升级，请先运行 `python -m pip install -r requirements.txt`。MediaPipe 使用 `opencv-contrib-python`，请避免同时安装两个版本的 `cv2`。

在「识别模型」下拉框里可以对比两种摄像头方案。

- **自训关键点 MLP（默认）**　每帧定位一次单手，从 21 个关键点计算 25 个几何特征，由自训网络输出三类概率。最高分低于 65% 时提示调整手势。此模式不使用手势模板或 CNN 加权。
- **原方案 · 增强 CNN 融合**　先定位手部，遮去外围背景，再把手指伸展程度与姿态模板的相似度（70%）和增强 CNN 的分类结果（30%）加权。也可选择其他三组图像模型进行融合。

两种方案都在最近三帧中至少两次一致后确认手势，未检测到手时暂停对战。切换模型会清空旧帧的投票，保留已结算的比分。实时耗时计入手部定位和分类，不含视频传输和等待多帧确认的时间。

照片 MLP 的分类结果完全来自自训网络，耗时包含手部定位。核对原四组实验时请在图片上传模式选择对应的图像模型，它们使用整张图片，仅对模型前向计算计时。

### 评估已有模型

按本机已有的权重选择命令。若只训练了增强组，请只运行第二条。评估需要预处理时生成的同一份数据索引与测试图片。

```bash
python backend/evaluate.py --exp all
python backend/evaluate.py --exp exp3_augment
```

训练和评估默认使用 CPU。已安装支持 CUDA 的 PyTorch 时，可在两条命令中均追加 `--device cuda`。比较耗时请在同一设备使用 `--exp all`。运行会更新对应的实验文件。

### 预测一张图片

以下示例在仓库根目录的 Git Bash 中执行，使用增强组权重和一张已解压的测试图。将路径替换为本地手势图片即可预测自己的图片。只做单图推理时，准备好[相应权重](models/README.md)和图片即可，无需重新生成索引。

```bash
python - <<'PY'
import torch
from PIL import Image
from backend.model import load_checkpoint

model, transform, info = load_checkpoint("models/exp3_augment.pt")
with Image.open("data/images/rps-test-set/paper/testpaper03-00.png") as image:
    x = transform(image.convert("RGB")).unsqueeze(0)
with torch.inference_mode():
    scores = model(x).softmax(dim=1)[0]
index = scores.argmax().item()
print(info["classes"][index], f"{scores[index].item():.2%}")
PY
```

输出为类别和该类别的 softmax 得分。类别顺序为 `rock`（石头）、`paper`（布）、`scissors`（剪刀）。用本次 E3 权重时，[逐图记录](experiments/exp3_augment_predictions.csv)中这张图片的预测为 `paper`。

## 查看结果与导出报告

- [汇总表](experiments/results_summary.csv)记录训练配置、最佳轮次、准确率、宏平均精确率、召回率、F1 和单图耗时。分类指标使用 0–1 的小数。
- 每组的 `*_history.csv` 和 `*_curves.png` 记录训练及验证过程。`*_predictions.csv` 和 `*_confusion_matrix.png` 记录测试结果，混淆矩阵的行表示真实类别，列表示预测类别。
- 单图耗时以毫秒计，使用 6 个 CPU 线程，预热 20 次后对全部测试图逐张计时，仅覆盖模型前向计算。
- 在支持 Markdown 表格、HTML 分页和本地图片的工具中打开 [docs/report.md](docs/report.md)，保留与 `experiments/` 和 `docs/cases/` 的相对路径。使用 A4 纵向导出 PDF。交稿前核实 AI 使用情况，并填写成员实际贡献。
