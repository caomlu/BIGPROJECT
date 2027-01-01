# 手势识别集成测试与案例

在 Windows x64、Python 3.13.14、CPU 环境下，四组模型都能接收浏览器上传的手势图。页面显示的类别和三项概率与独立调用后端得到的结果一致，比较精度为页面显示的 0.1 个百分点。摄像头测试使用 Edge 的虚拟视频设备，覆盖浏览器采集、传帧、推理、显示和结算。实体摄像头、真实光照及现场识别率仍待验证。

## 一张图为什么会判出不同的手势

同一张 `testscissors03-00.png` 在增强 CNN 下被识别为剪刀，得分 91.5%。换成基础 CNN 后，石头得到 90.0%，剪刀只有 9.9%。两次上传使用相同像素，改变模型就改变了结果。高分也可能伴随误判。

| 增强 CNN · 正确 | 基础 CNN · 错误 |
| --- | --- |
| [![增强组识别为剪刀](cases/exp3_augment-testscissors03-00.png)](cases/exp3_augment-testscissors03-00.png) | [![基线组误判成石头](cases/exp1_baseline-testscissors03-00.png)](cases/exp1_baseline-testscissors03-00.png) |

以下表格中的文件名可打开完整截图。真实类别取自官方测试集目录，得分取自该次页面预测。样本按现有测试记录挑选，不能用这七次展示估算总体准确率。

### 三个成功案例

| 截图 | 模型 | 真实 → 预测 | 最高得分 | 观察 |
| --- | --- | --- | ---: | --- |
| [testrock01-00.png](cases/exp3_augment-testrock01-00.png) | E3 | 石头 → 石头 | 97.2% | 拳头从侧后方可见，四指收拢，拇指压在侧面。 |
| [testpaper03-00.png](cases/exp3_augment-testpaper03-00.png) | E3 | 布 → 布 | 42.5% | 四指并拢，布仅领先石头 6.2 个百分点，适合演示分数接近时如何读图。 |
| [testscissors03-00.png](cases/exp3_augment-testscissors03-00.png) | E3 | 剪刀 → 剪刀 | 91.5% | 两根伸直的手指形成窄 V 形，剪刀明显领先。 |

### 四个失败案例

以下原因是依据画面提出的假设，尚未通过单独控制视角、手指间距等变量验证。

| 截图 | 模型 | 真实 → 预测 | 最高得分 | 可能原因 |
| --- | --- | --- | ---: | --- |
| [testrock01-12.png](cases/exp3_augment-testrock01-12.png) | E3 | 石头 → 布 | 96.0% | 与同序列第 00 帧相比，手背挡住了弯曲的手指，凸起的指节可能被当作张开手掌的指尖。 |
| [testscissors03-00.png](cases/exp1_baseline-testscissors03-00.png) | E1 | 剪刀 → 石头 | 90.0% | 两指夹角较小，缩小到 96 × 96 后细窄的指缝可能不如收拢的手背轮廓突出。 |
| [testpaper02-14.png](cases/exp2_transfer-testpaper02-14.png) | E2 | 布 → 剪刀 | 58.9% | 拇指几乎被遮住，伸展的手指之间出现多个 V 形间隙，可能与剪刀的局部轮廓混淆。 |
| [testpaper03-00.png](cases/exp4_lr-testpaper03-00.png) | E4 | 布 → 石头 | 94.4% | 四指紧贴，手掌和手指连成一整块，紧凑的外轮廓可能更像握拳。 |

### 摄像头与对战

![虚拟摄像头实时预测和第一局结算](cases/camera.png)

录像由两张官方测试图 `testpaper01-00.png` 和 `testscissors01-00.png` 循环组成。浏览器通过摄像头接口读取，按前端原有流程裁剪并编码为 JPEG，再传给模型。测试观察到了布和剪刀两次不同的识别结果。点击「开始对战」后比分只变化一次。截图中上方为实时预测，下方保留上局双方出拳。关闭摄像头后预测恢复为等待状态，对战按钮禁用，清零后胜、平、负均为 0。

截图中的单次前向耗时会随机器负载变化。比较速度请用同一设备预热后的[离线评估结果](../experiments/results_summary.csv)。

## 数据、权重与复现检查

| 页面选项 | 本地文件 | 测试集正确数 | 准确率 |
| --- | --- | ---: | ---: |
| E1 基础 CNN | `models/exp1_baseline.pt` | 326 / 372 | 87.63% |
| E2 MobileNetV2 · 迁移学习 | `models/exp2_transfer.pt` | 330 / 372 | 88.71% |
| E3 增强 CNN | `models/exp3_augment.pt` | 359 / 372 | 96.51% |
| E4 低学习率 CNN | `models/exp4_lr.pt` | 312 / 372 | 83.87% |

- **安装与复训**　在独立虚拟环境执行 `pip install -r requirements.txt` 和 `pip check`，十项直接依赖均可导入。复用本地两份原始 ZIP 和 MobileNetV2 官方预训练缓存，从头生成索引、训练四组各 10 轮并评估。新索引与原索引逐字节一致，四组共 1,488 条预测的样本名、真实类别和预测类别均与原记录一致。用新权重启动独立服务后，浏览器测试再次通过。本轮未重测数据和预训练参数的首次联网下载。
- **数据隔离**　重新解码全部 2,892 张图片并计算 RGB 摘要。训练 2,160 张、验证 360 张、测试 372 张，任意两个集合的路径、像素摘要和来源序列交集均为零。只有训练集参与参数更新和随机增强，最佳轮次按验证集选取。此检查不能排除不同序列中外观相似的样本。
- **真实推理**　前端经 `backend.model.load_checkpoint` 加载模型、类别顺序与预处理，执行 `model(tensor)` 后取 softmax。图片上传与摄像头共用这条路径。测试对照后端输出和页面，未发现固定预测值。四份权重内的实验名、结构、类别和索引摘要匹配，逐图复核共 1,488 条。
- **测试边界**　摄像头视频是测试素材，浏览器仍实际调用摄像头接口。接入实体设备时，应另行验证权限弹窗、设备占用、弱光、运动模糊和复杂背景。

## 如何重跑

先按 [README 的运行方式](../README.md#运行方式)完成四组训练和评估，保持 Streamlit 在本机 8501 端口运行。在仓库根目录另开 Git Bash，使用已安装 Microsoft Edge 的 Windows 机器执行以下命令。Playwright 仅用于浏览器测试。

```bash
source .venv/Scripts/activate
python tests/check_data.py
python -m pip install playwright==1.66.1
python tests/browser_cases.py
```

如果页面使用其他端口，追加 `--port 端口号`。需要重新采集截图时运行 `python tests/browser_cases.py --screenshots`。该命令会更新 `docs/cases/` 下的同名文件。请同步核对报告中的随机胜负和案例表中的分数。

**素材来源**　截图内的手势来自 Laurence Moroney 的 [Rock Paper Scissors](https://laurencemoroney.com/datasets.html)，按 [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) 署名使用。上传示例按页面尺寸缩放，虚拟视频做了镜像、缩放与 JPEG 编码。仓库只收录测试页面截图和测试代码。
