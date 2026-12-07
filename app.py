from pathlib import Path

import streamlit as st
import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms

st.set_page_config(page_title="交通标志识别", page_icon="🚦")
st.title("交通标志识别与模型对比系统")
st.write("上传一张交通标志图片，使用本地训练得到的 ResNet18 模型进行预测。")

weights_path = Path("artifacts/resnet18_best.pt")
if not weights_path.exists():
    st.info("尚未找到训练权重。请先按 README 下载并整理数据，再运行训练脚本。")
    st.stop()

checkpoint = torch.load(weights_path, map_location="cpu", weights_only=False)
classes = checkpoint["classes"]
size = checkpoint.get("image_size", 64)

@st.cache_resource
def load_model(path: str, n_classes: int):
    net = models.resnet18(weights=None)
    net.fc = nn.Linear(net.fc.in_features, n_classes)
    state = torch.load(path, map_location="cpu", weights_only=False)
    net.load_state_dict(state["state_dict"])
    net.eval()
    return net

model = load_model(str(weights_path), len(classes))
image_file = st.file_uploader("选择图片", type=["png", "jpg", "jpeg", "webp"])
if image_file:
    image = Image.open(image_file).convert("RGB")
    st.image(image, caption="待识别图片", width=320)
    tf = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,) * 3, (0.5,) * 3),
    ])
    with torch.inference_mode():
        probs = model(tf(image).unsqueeze(0)).softmax(dim=1)[0]
    values, indices = probs.topk(min(5, len(classes)))
    st.subheader(f"预测类别：{classes[indices[0].item()]}")
    st.metric("置信度", f"{values[0].item():.1%}")
    st.caption("Top-5 预测")
    for score, idx in zip(values.tolist(), indices.tolist()):
        st.write(f"类别 {classes[idx]}：{score:.1%}")
