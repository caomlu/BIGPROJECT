// Streamlit component: keep the live stream in the browser, send square RGB snapshots.
export default function ({ parentElement, setStateValue, data }) {
  const host = parentElement.querySelector(".camera");
  if (host.renderId !== data) {
    host.renderId = data;
    host.pendingSince = 0;
  }
  if (host.dispose) return host.dispose;
  const video = host.querySelector("video");
  const hint = host.querySelector("p");
  const toggle = host.querySelector("button");
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = 384;
  const ctx = canvas.getContext("2d");
  // Match the mirrored preview so the player sees the model's input.
  ctx.setTransform(-1, 0, 0, 1, canvas.width, 0);
  let stream, timer, disposed = false;

  function release() {
    clearInterval(timer);
    if (stream) stream.getTracks().forEach(track => track.stop());
    stream = null;
    video.srcObject = null;
  }

  function stop(message) {
    release();
    video.hidden = true;
    hint.hidden = false;
    hint.textContent = message;
    toggle.disabled = false;
    toggle.textContent = "开启摄像头";
    setStateValue("frame", null);
  }

  function capture() {
    if (!host.isConnected) return release();
    if (!stream || video.readyState < 2 || !video.videoWidth) return;
    // Limit outstanding events on slower machines, with recovery after a lost update.
    const now = Date.now();
    if (now - host.pendingSince < 1800) return;
    host.pendingSince = now;
    const w = video.videoWidth, h = video.videoHeight, size = Math.min(w, h);
    ctx.drawImage(video, (w-size)/2, (h-size)/2, size, size, 0, 0, 384, 384);
    // Static frames can have identical JPEGs. Give each capture one vote.
    setStateValue("frame", {id: now, image: canvas.toDataURL("image/jpeg", 0.9)});
  }

  toggle.onclick = async () => {
    if (stream) return stop("摄像头已关闭");
    if (!navigator.mediaDevices?.getUserMedia) {
      return stop("请使用 localhost 或 HTTPS 打开页面，或改用图片上传。");
    }
    toggle.disabled = true;
    hint.textContent = "请在浏览器中允许使用摄像头";
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        video: {facingMode: "user", width: {ideal: 720}}, audio: false
      });
      if (disposed || !host.isConnected) return release();
      video.srcObject = stream;
      await video.play();
      if (disposed || !host.isConnected) return release();
      stream.getVideoTracks()[0].onended = () => stop("摄像头已断开，请重新开启。");
      video.hidden = false;
      hint.hidden = true;
      toggle.disabled = false;
      toggle.textContent = "关闭摄像头";
      capture();
      timer = setInterval(capture, 320);
    } catch (error) {
      if (!disposed) stop(error.name === "NotAllowedError"
        ? "未获得摄像头权限。请允许访问后重试，或上传图片。"
        : "摄像头不可用，请检查设备是否连接或正被占用。");
    }
  };
  host.dispose = () => {
    disposed = true;
    release();
    window.removeEventListener("pagehide", host.dispose);
  };
  window.addEventListener("pagehide", host.dispose);
  return host.dispose;
}
