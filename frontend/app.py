"""Run from the project root with streamlit run frontend/app.py."""
import base64
import io
import secrets
import sys
from pathlib import Path
from time import perf_counter_ns

import streamlit as st
import torch
from PIL import Image, ImageOps

FRONTEND = Path(__file__).resolve().parent
ROOT = FRONTEND.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.model import EXPERIMENTS, MODELS, load_checkpoint
from backend.live import HandDetector, StableGesture, live_scores
from backend.photo import WEIGHTS as PHOTO_WEIGHTS, camera_mlp_scores, load_photo, photo_scores
from frontend.hands import hand, poster

NAMES = {"rock": "石头", "scissors": "剪刀", "paper": "布"}
BEATS = {"rock": "scissors", "scissors": "paper", "paper": "rock"}
MODE_NAMES = {
    "photo_mlp": "实拍照片 · 关键点 MLP",
    "exp1_baseline": "基础 CNN",
    "exp2_transfer": "MobileNetV2 · 迁移学习",
    "exp3_augment": "增强 CNN",
    "exp4_lr": "低学习率 CNN",
}
PREFERRED = "exp3_augment"
CAMERA_NAMES = {
    "photo_mlp": "自训关键点 MLP",
    **{name: f"融合 · {MODE_NAMES.get(name, name)}" for name in EXPERIMENTS},
    PREFERRED: "原方案 · 增强 CNN 融合",
}
CAMERA = st.components.v2.component(
    "rps_live_camera",
    html="""<div class="camera">
        <video hidden muted playsinline></video>
        <p>将单手放在画面中央，尽量使用浅色背景</p>
        <button type="button">开启摄像头</button>
    </div>""",
    css="""
    .camera {display:grid;justify-items:center;gap:12px;color:#383a55;text-align:center}
    video,p {border-radius:16px;background:#eef0ff;margin:0}
    video {width:min(100%,340px);aspect-ratio:1;object-fit:cover;transform:scaleX(-1)}
    p {box-sizing:border-box;width:100%;padding:100px 24px;line-height:1.7}
    button {cursor:pointer;border:2px solid #20233f;border-radius:10px;background:#fff;
        color:#20233f;padding:9px 18px;font:600 15px sans-serif}
    button:hover {background:#ffdd64} button:disabled {opacity:.6}
    """,
    js=(FRONTEND / "camera.js").read_text(encoding="utf-8"),
)


@st.cache_resource(max_entries=5, show_spinner=False)
def load_model(exp, revision):
    # The modification time and size invalidate this cache after retraining.
    if exp == "photo_mlp":
        return load_photo()
    model, transform, info = load_checkpoint(MODELS / f"{exp}.pt", device="cpu")
    labels = info["classes"]
    if (len(labels) != 3 or set(labels) != set(NAMES)
            or info.get("exp") != exp or info["architecture"] != EXPERIMENTS[exp][0]):
        raise ValueError("Checkpoint metadata mismatch")
    torch.set_num_threads(6)
    return model, transform, labels


@torch.inference_mode()
def predict(bundle, image):
    model, transform, labels = bundle
    tensor = transform(image.convert("RGB")).unsqueeze(0)
    start = perf_counter_ns()
    logits = model(tensor)
    elapsed = (perf_counter_ns() - start) / 1e6
    if logits.shape != (1, 3) or not torch.isfinite(logits).all():
        raise ValueError("Invalid classifier output")
    probabilities = dict(zip(labels, logits[0].softmax(dim=0).tolist()))
    return probabilities, elapsed


def play(player):
    if player not in BEATS:
        return
    computer = secrets.choice(tuple(NAMES))
    if player == computer:
        outcome = "平局"
    elif BEATS[player] == computer:
        outcome = "你赢了"
    else:
        outcome = "电脑赢了"
    st.session_state.scores[outcome] += 1
    st.session_state.last_round = (player, computer, outcome)


def reset():
    st.session_state.scores = {"你赢了": 0, "平局": 0, "电脑赢了": 0}
    st.session_state.last_round = None


def scoreboard():
    scores = st.session_state.scores
    with st.container(key="scoreboard"):
        left, right = st.columns([5, 1], vertical_alignment="center")
        left.html(f"""
        <div class="scores"><strong>第 {sum(scores.values()) + 1} 局</strong>
          <span>我方胜 <b>{scores['你赢了']}</b></span>
          <span>平局 <b>{scores['平局']}</b></span>
          <span>电脑胜 <b>{scores['电脑赢了']}</b></span>
        </div>""")
        right.button("清零", on_click=reset, icon=":material/restart_alt:", width="stretch")


def upload():
    file = st.file_uploader("上传手势图片", type=["jpg", "jpeg", "png"],
                            max_upload_size=10, label_visibility="collapsed", key="photo")
    if file is not None:
        st.session_state.pop("example", None)
        raw = file.getvalue()
    else:
        if "example" not in st.session_state:
            st.html(poster())
        folder = ROOT / "data" / "images" / "rps-test-set"
        if folder.is_dir() and st.button("随机试一张示例", icon=":material/shuffle:", width="stretch"):
            choices = list(folder.glob("*/*.png"))
            if choices:
                st.session_state.example = secrets.choice(choices).read_bytes()
                st.rerun()
        raw = st.session_state.get("example")
    return raw


@st.cache_resource(show_spinner="正在加载手部检测器…")
def hand_detector():
    return HandDetector()


def get_detector():
    try:
        return hand_detector()
    except Exception as exc:
        st.error(f"手部检测器未就绪（{type(exc).__name__}）。请检查依赖和定位模型。")
        st.code("python -m pip install -r requirements.txt\npython -m backend.live")
        return None


def photo_prediction(model, image):
    detector = get_detector()
    if detector is None:
        return None, "检测不可用"
    start = perf_counter_ns()
    scores, status = photo_scores(detector, image, model)
    if scores is None:
        return None, status
    return (scores, (perf_counter_ns() - start) / 1e6), ""


def camera_prediction(model, exp):
    detector = get_detector()
    if detector is None:
        return None, "检测不可用"
    # Wake the capture loop only when Streamlit has processed the previous event.
    frame = CAMERA(key="camera", data=str(perf_counter_ns()), default={"frame": None},
                   on_frame_change=lambda: None).frame
    if not frame or model is None:
        st.session_state.pop("tracking", None)
        return None, "等待出拳"

    if st.session_state.get("live_exp") != exp or "tracking" not in st.session_state:
        st.session_state.tracking = StableGesture()
        st.session_state.live_exp = exp
    raw = base64.b64decode(frame["image"].split(",", 1)[1], validate=True)
    image = read_image(raw)
    start = perf_counter_ns()
    if exp == "photo_mlp":
        scores, status = camera_mlp_scores(detector, image, model)
    else:
        scores, status = live_scores(detector, image, lambda crop: predict(model, crop))
    stable = st.session_state.tracking.update(frame["id"], scores)
    elapsed = (perf_counter_ns() - start) / 1e6
    if stable is None:
        return None, status or "保持手势"
    return (stable, elapsed), ""


def read_image(raw):
    with Image.open(io.BytesIO(raw), formats=("PNG", "JPEG")) as source:
        if source.width * source.height > 25_000_000:
            raise ValueError("Image too large")
        image = ImageOps.exif_transpose(source)
        if "A" in image.getbands() or "transparency" in image.info:
            rgba = image.convert("RGBA")
            image = Image.new("RGB", rgba.size, "white")
            image.paste(rgba, mask=rgba.getchannel("A"))
        return image.convert("RGB")


def recognition(result, status="等待出拳"):
    probabilities, elapsed = result if result else ({}, None)
    player = max(probabilities, key=probabilities.get) if probabilities else None
    latency = f"{elapsed:.2f} ms" if result else "— ms"
    rows = []
    for key, name in NAMES.items():
        value = probabilities.get(key, 0) * 100
        caption = f"{value:.1f}%" if result else "—"
        rows.append(f"""<div class="prob {'best' if key == player else ''}">
           <span>{name}</span><div class="track"><div style="width:{value}%"></div></div>
           <b>{caption}</b></div>""")
    st.html(f"""<div class="result"><div class="line">
      <span>识别结果</span><strong>{NAMES.get(player, status)}</strong>
      <small>推理　{latency}</small></div>{''.join(rows)}</div>""")
    return player


def duel(player):
    last = st.session_state.last_round
    if last:
        left, right, message = last
        title = f"第 {sum(st.session_state.scores.values())} 局 · {message}"
    else:
        left, right = player, None
        title = "准备对战" if player else "等待手势"
    st.html(f"""<div class="duel">
       <div>{hand(left, '#ffda5a')}<b>你 · {NAMES.get(left, '待出拳')}</b></div>
       <div class="versus"><em>VS</em><strong>{title}</strong></div>
       <div>{hand(right, '#91e1cf')}<b>电脑 · {NAMES.get(right, '待出拳')}</b></div>
    </div>""")
    st.button("开始对战", type="primary", width="stretch", disabled=player is None,
              on_click=play, args=(player,), icon=":material/sports_esports:")


def main():
    st.set_page_config(page_title="猜拳擂台 · 石头剪刀布", page_icon="✌️", layout="wide")
    st.html(FRONTEND / "style.css")
    if "scores" not in st.session_state:
        reset()
    brand, picker = st.columns([1.5, 1], vertical_alignment="center")
    brand.html(f"""<div class="brand"><div>{hand("scissors", "#ffdc55")}</div>
      <section><h1>猜拳擂台</h1><span>石头 · 剪刀 · 布</span></section></div>""")
    initial_source = "实时摄像头" if st.query_params.get("mode") == "camera" else "图片上传"
    source = st.session_state.get("input_source", initial_source)
    choices = ["photo_mlp", *EXPERIMENTS]
    names = CAMERA_NAMES if source == "实时摄像头" else MODE_NAMES
    available = [name for name in choices if (MODELS / f"{name}.pt").is_file()]
    default = next((e for e in ("photo_mlp", PREFERRED) if e in available), (available or choices)[0])
    exp = picker.selectbox(
        "识别模型", choices, index=choices.index(default),
        format_func=lambda name: names.get(name, name) + ("" if name in available else " · 缺少权重"),
        key="model_choice" if source == "图片上传" else "camera_model_choice",
    )
    model = None
    path = PHOTO_WEIGHTS if exp == "photo_mlp" else MODELS / f"{exp}.pt"
    try:
        stat = path.stat()
        with st.spinner("加载识别模型…"):
            model = load_model(exp, (stat.st_mtime_ns, stat.st_size))
    except FileNotFoundError:
        st.warning(f"尚未找到 models/{path.name}。请选择其他模型，或训练该组后刷新页面。")
        cmd = "python -m backend.train_photo" if exp == "photo_mlp" else f"python backend/train.py --exp {exp}"
        st.code(cmd, language="bash")
    except Exception as exc:
        st.error(f"无法加载 {path.name}（{type(exc).__name__}）。请检查权重是否完整且与所选实验匹配。")

    play_area(model, exp, source, initial_source)
    st.html('<div class="rules">石头胜剪刀　 ·　 剪刀胜布　 ·　 布胜石头</div>')


@st.fragment
def play_area(model, exp, selected_source, initial_source):
    # Camera events only refresh this area, without reloading the model and CSS.
    scoreboard()
    source, board = st.columns(2, gap="medium")
    result = None
    status = "等待出拳"
    with source, st.container(key="capture"):
        mode = st.segmented_control("输入方式", ["图片上传", "实时摄像头"], default=initial_source,
                                    required=True, label_visibility="collapsed", width="stretch", key="input_source")
        if mode != selected_source:
            # Rebuild the picker when switching between the photo and video models.
            st.rerun()
        try:
            if mode == "实时摄像头":
                result, status = camera_prediction(model, exp)
            else:
                st.session_state.pop("tracking", None)
                raw = upload()
                if raw:
                    image = read_image(raw)
                    preview = image.copy()
                    preview.thumbnail((600, 600))
                    st.image(preview, width="stretch")
                    if model is not None and exp == "photo_mlp":
                        result, status = photo_prediction(model, image)
                    elif model is not None:
                        result = predict(model, image)
        except (OSError, ValueError, IndexError, Image.DecompressionBombError):
            st.error("无法读取图片，请使用清晰的 JPG 或 PNG，像素总数不超过 2500 万。")
        except RuntimeError:
            st.error("本次推理未完成，请更换图片或模型重试。")
        if mode == "实时摄像头":
            st.caption("只伸一只手，露出手腕和指尖。握紧拳头或用食指与中指比 V，保持半秒。")
        elif exp == "photo_mlp":
            st.caption("请拍入一只完整的手，露出手腕和指尖。手太小时可先裁去多余背景。")
        else:
            st.caption("当前模型直接识别整张图。手机照片推荐选择「实拍照片 · 关键点 MLP」。")

    with board, st.container(key="battle"):
        player = recognition(result, status)
        duel(player)
        if mode == "实时摄像头":
            if exp == "photo_mlp":
                st.caption("自训 MLP 根据手部关键点分类，最近三帧中两次一致后确认。")
            else:
                st.caption("融合模式使用 70% 手指姿态评分和 30% 图像模型评分。")
            if st.session_state.last_round:
                st.caption("对战区保留上一局结果，下一局使用上方实时手势。")
        elif exp == "photo_mlp":
            st.caption("自训 MLP 根据手部关键点分类，耗时包含手部定位。")


if __name__ == "__main__":
    main()
