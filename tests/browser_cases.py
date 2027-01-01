"""End-to-end regression test for a local Streamlit instance and its saved weights."""
import argparse
import io
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from PIL import Image, ImageOps
from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.model import MODELS, load_checkpoint

LABELS = {"rock": "石头", "paper": "布", "scissors": "剪刀"}
MODELS_UI = {
    "exp1_baseline": "基础 CNN",
    "exp2_transfer": "MobileNetV2 · 迁移学习",
    "exp3_augment": "增强 CNN",
    "exp4_lr": "低学习率 CNN",
}
CASES = [
    ("exp3_augment", "testrock01-00.png"),
    ("exp3_augment", "testpaper03-00.png"),
    ("exp3_augment", "testscissors03-00.png"),
    ("exp3_augment", "testrock01-12.png"),
    ("exp1_baseline", "testscissors03-00.png"),
    ("exp2_transfer", "testpaper02-14.png"),
    ("exp4_lr", "testpaper03-00.png"),
]
TEST = ROOT / "data/images/rps-test-set"


def check_photos(page):
    picker = page.get_by_role("combobox", name="识别模型")
    expect(picker).to_have_value("实拍照片 · 关键点 MLP")
    field = page.locator('input[type="file"]')
    start = page.get_by_role("button", name="开始对战")
    for label in ("scissors", "rock", "paper"):
        with Image.open(TEST / label / f"test{label}01-00.png") as image:
            portrait = ImageOps.pad(image.convert("RGB"), (720, 960), color="#ccbca4")
            buf = io.BytesIO()
            portrait.save(buf, "JPEG", quality=90)
        field.set_input_files({"name": f"{label}.jpg", "mimeType": "image/jpeg", "buffer": buf.getvalue()})
        expect(page.locator(".result strong")).to_have_text(LABELS[label], timeout=25000)
        expect(start).to_be_enabled()
    empty = io.BytesIO()
    Image.new("RGB", (720, 960), "#aaaaaa").save(empty, "PNG")
    field.set_input_files({"name": "empty.png", "mimeType": "image/png", "buffer": empty.getvalue()})
    expect(page.locator(".result strong")).to_have_text("未检测到完整手势")
    expect(start).to_be_disabled()
    print("Portrait uploads and no-hand rejection passed", flush=True)


def video_fixture(path):
    # Include an empty interval to verify that the previous gesture is cleared.
    with path.open("wb") as video:
        for name in ("testpaper01-00.png", "testscissors01-00.png", None, "testrock01-00.png"):
            if name is None:
                buf = io.BytesIO()
                Image.new("RGB", (384, 384), "#888888").save(buf, "JPEG")
                video.write(buf.getvalue() * 90)
                continue
            with Image.open(next(TEST.glob(f"*/{name}"))) as image:
                buf = io.BytesIO()
                ImageOps.mirror(image.convert("RGB")).resize((384, 384)).save(buf, "JPEG", quality=95)
                video.write(buf.getvalue() * 90)


@torch.inference_mode()
def check_uploads(page, capture):
    chooser = page.locator('input[type="file"]')
    expect(page.get_by_role("button", name="开始对战")).to_be_disabled()
    for exp, filename in CASES:
        source = next(TEST.glob(f"*/{filename}"))
        model, transform, info = load_checkpoint(MODELS / f"{exp}.pt")
        with Image.open(source) as image:
            probs = model(transform(image.convert("RGB")).unsqueeze(0)).softmax(1)[0]
        scores = dict(zip(info["classes"], probs.tolist()))
        winner = max(scores, key=scores.get)
        picker = page.get_by_role("combobox", name="识别模型")
        if picker.input_value() != MODELS_UI[exp]:
            page.get_by_role("button", name="Open", exact=True).click()
            page.get_by_role("option", name=MODELS_UI[exp], exact=True).click()
        expect(picker).to_have_value(MODELS_UI[exp])
        chooser.set_input_files(source)
        # Streamlit truncates long file names in the visible file chip.
        expect(page.get_by_role("button", name=f"Remove {filename}", exact=True)).to_be_visible()
        expect(page.locator(".result strong")).to_have_text(LABELS[winner])
        expect(page.locator(".prob b")).to_have_text([f"{scores[k]:.1%}" for k in ("rock", "scissors", "paper")])
        expect(page.locator(".result small")).to_have_text(re.compile(r"推理\s+\d+\.\d+ ms"))
        expect(page.locator(".st-key-capture img").last).to_be_visible()
        print(exp, filename, source.parent.name, winner, f"{scores[winner]:.1%}", flush=True)
        if capture:
            page.screenshot(path=ROOT / "docs/cases" / f"{exp}-{source.stem}.png")

    # A real JPEG upload uses a different encoding from the test set PNG files.
    buf = io.BytesIO()
    with Image.open(next(TEST.glob("scissors/testscissors01-00.png"))) as im:
        im.convert("RGB").save(buf, "JPEG")
    chooser.set_input_files({"name": "sample.jpg", "mimeType": "image/jpeg", "buffer": buf.getvalue()})
    expect(page.get_by_role("button", name="Remove sample.jpg")).to_be_visible()
    with Image.open(io.BytesIO(buf.getvalue())) as jpeg:
        probabilities = model(transform(jpeg).unsqueeze(0)).softmax(1)[0]
    jpeg_scores = dict(zip(info["classes"], probabilities.tolist()))
    expect(page.locator(".prob b")).to_have_text([f"{jpeg_scores[k]:.1%}" for k in ("rock", "scissors", "paper")])
    expect(page.get_by_role("button", name="开始对战")).to_be_enabled()
    print("JPEG uploaded", flush=True)


def check_camera(page, capture):
    page.get_by_role("radio", name="实时摄像头").click()
    picker = page.get_by_role("combobox", name="识别模型")
    mlp = "自训关键点 MLP"
    fusion = "原方案 · 增强 CNN 融合"
    has_mlp = (MODELS / "photo_mlp.pt").is_file()
    expect(picker).to_have_value(mlp if has_mlp else fusion)
    start = page.get_by_role("button", name="开始对战")
    expect(start).to_be_disabled()
    page.get_by_role("button", name="开启摄像头").click()
    expect(page.get_by_role("button", name="关闭摄像头")).to_be_visible()
    check_stream(page, start)
    if has_mlp:
        # Wait for the new pipeline to render, not just the picker's local value.
        page.get_by_role("button", name="Open", exact=True).click()
        page.get_by_role("option", name=fusion, exact=True).click()
        expect(picker).to_have_value(fusion)
        expect(page.get_by_text("融合模式使用", exact=False)).to_be_visible()
        expect(page.get_by_role("button", name="关闭摄像头")).to_be_visible()
        check_stream(page, start)
        page.get_by_role("button", name="Open", exact=True).click()
        page.get_by_role("option", name=mlp, exact=True).click()
        expect(picker).to_have_value(mlp)
        expect(page.get_by_text("自训 MLP 根据手部关键点分类，最近三帧", exact=False)).to_be_visible()
        expect(page.locator(".result strong")).to_have_text(re.compile("^(布|剪刀|石头)$"))
        expect(start).to_be_enabled()
    start.click()
    expect(page.locator(".scores strong")).to_have_text("第 2 局")
    expect(page.locator(".versus strong")).to_contain_text("第 1 局")
    if capture:
        page.screenshot(path=ROOT / "docs/cases/camera.png")
    page.get_by_role("button", name="关闭摄像头").click()
    expect(page.locator(".result strong")).to_have_text("等待出拳")
    expect(start).to_be_disabled()
    assert sum(map(int, page.locator(".scores b").all_text_contents())) == 1
    page.get_by_role("button", name="清零").click()
    expect(page.locator(".scores b")).to_have_text(["0", "0", "0"])


def check_stream(page, start):
    print("Camera model:", page.get_by_role("combobox", name="识别模型").input_value(), flush=True)
    for gesture in ("布", "剪刀", "未检测到手", "石头"):
        expect(page.locator(".result strong")).to_have_text(gesture, timeout=20000)
        if gesture == "未检测到手":
            expect(start).to_be_disabled()
            expect(page.locator(".prob b")).to_have_text(["—", "—", "—"])
            print("Empty camera frame rejected", flush=True)
            continue
        expect(start).to_be_enabled()
        print("Camera:", page.locator(".result").inner_text(), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8501)
    parser.add_argument("--screenshots", action="store_true", help="Refresh docs/cases with new screenshots")
    args = parser.parse_args()
    torch.set_num_threads(6)
    expect.set_options(timeout=12000)
    with TemporaryDirectory() as tmp, sync_playwright() as pw:
        file = Path(tmp) / "gestures.mjpeg"
        video_fixture(file)
        browser = pw.chromium.launch(channel="msedge", headless=True, args=[
            "--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream",
            f"--use-file-for-fake-video-capture={file}",
        ])
        try:
            page = browser.new_page(viewport={"width": 1190, "height": 770}, locale="en-US")
            page.set_default_timeout(15000)
            page.goto(f"http://127.0.0.1:{args.port}")
            if (MODELS / "photo_mlp.pt").is_file():
                check_photos(page)
            check_uploads(page, args.screenshots)
            check_camera(page, args.screenshots)
            page.goto(f"http://127.0.0.1:{args.port}/?mode=camera")
            expect(page.get_by_role("button", name="开启摄像头")).to_be_visible()
            if (MODELS / "photo_mlp.pt").is_file():
                expect(page.get_by_role("combobox", name="识别模型")).to_have_value("自训关键点 MLP")
            print("Browser integration passed")
        finally:
            browser.close()


if __name__ == "__main__":
    main()
