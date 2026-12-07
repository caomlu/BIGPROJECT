# 交通标志识别与模型对比系统

人工智能导论课程大作业。项目使用 GTSRB 交通标志数据集，完成图像分类模型训练、对比评估和交互式演示。

## 项目目标

用户上传一张交通标志图片，系统预测其类别并展示置信度。实验比较传统机器学习基线与深度学习模型，记录分类指标和推理耗时。

## 计划实现

- HOG + SVM 基线
- 小型 CNN
- ResNet18 迁移学习
- Streamlit 图片上传与预测界面
- Accuracy、Macro Precision、Macro Recall、Macro F1、混淆矩阵和推理耗时对比

## 数据集

使用 [GTSRB](https://benchmark.ini.rub.de/gtsrb_dataset.html)。下载并整理为 ImageFolder 目录：

```text
data/
  train/
    0/
    1/
    ...
  val/
    0/
    1/
    ...
```

类别目录名使用数字类别 ID。请勿将大型数据集或训练权重提交到 Git；遵循数据集的使用与引用要求。

## 本地运行

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python src/train.py --data-dir data --epochs 10
streamlit run app.py
```

首次训练会在 `artifacts/` 保存模型权重与类别映射。训练完成后可在网页中载入权重进行预测。

## 实验记录

每次实验保存验证集指标。最终报告应说明数据划分、预处理、模型设置、对比结果及失败案例；不要只报告准确率。

## 进度

- [x] 确定题目和数据集
- [x] 建立训练与演示项目骨架
- [ ] 整理数据集并运行训练
- [ ] 加入 HOG + SVM 和 CNN 对照实验
- [ ] 汇总实验、报告和演示视频
