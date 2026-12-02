"use strict";

const get = (id) => document.getElementById(id);
const photoInput = get("photo-input");
const photoStage = get("photo-stage");
const photoPreview = get("photo-preview");
const photoFooter = get("photo-footer");
const changePhoto = get("change-photo");
const uploadState = get("upload-state");
const originalView = get("original-view");
const overlayView = get("overlay-view");
const originalSize = get("file-size");
const form = get("measurement-form");
const fields = get("measurement-fields");
const referenceInput = get("reference");
const targetInput = get("target");
const heightInput = get("reference-height");
const measureButton = get("measure-button");
const busyStatus = get("busy-status");
const errorBox = get("error-box");
const resultPanel = get("result-panel");
const announcement = get("result-announcement");

let photoFile = null;
let originalUrl = null;
let result = null;
let activeRequest = null;

function showError(message) {
  errorBox.textContent = message;
  errorBox.hidden = !message;
}

function showPhoto(annotated) {
  const overlay = annotated && result?.overlay_data_url;
  const source = overlay || originalUrl;
  originalView.setAttribute("aria-pressed", String(!overlay));
  overlayView.setAttribute("aria-pressed", String(Boolean(overlay)));
  photoPreview.alt = overlay ? "带有参考物和待测物测量标注的照片" : "所选的原始照片";
  photoPreview.hidden = !source;
  if (source) {
    if (photoPreview.getAttribute("src") !== source) photoPreview.src = source;
  } else {
    photoPreview.removeAttribute("src");
  }
}

function clearResult() {
  result = null;
  announcement.textContent = "";
  resultPanel.hidden = true;
  get("view-switch").hidden = true;
  showPhoto(false);
}

function setBusy(busy) {
  fields.disabled = busy;
  measureButton.disabled = busy;
  photoInput.disabled = busy;
  changePhoto.disabled = busy;
  form.setAttribute("aria-busy", String(busy));
  busyStatus.hidden = !busy;
}

function setPhoto(file) {
  if (originalUrl) URL.revokeObjectURL(originalUrl);
  photoFile = file;
  originalUrl = file ? URL.createObjectURL(file) : null;
  uploadState.hidden = Boolean(file);
  photoFooter.hidden = !file;
  photoInput.tabIndex = file ? -1 : 0;
  get("file-name").textContent = file?.name || "";
  originalSize.textContent = "";
  clearResult();
}

function selectPhoto(file) {
  if (file.type && !/^image\/(jpeg|png|webp)$/i.test(file.type)) {
    setPhoto(null);
    photoInput.value = "";
    showError("请选择 JPEG、PNG 或 WebP 格式的照片。");
    return;
  }
  showError("");
  setPhoto(file);
}

photoInput.addEventListener("change", () => {
  const file = photoInput.files[0];
  if (file && !activeRequest) selectPhoto(file);
});
changePhoto.addEventListener("click", () => {
  photoInput.value = "";
  photoInput.click();
});

photoStage.addEventListener("dragover", (event) => {
  if (!event.dataTransfer?.types.includes("Files")) return;
  event.preventDefault();
  event.dataTransfer.dropEffect = activeRequest ? "none" : "copy";
  photoStage.classList.toggle("is-dragging", !activeRequest);
});
photoStage.addEventListener("dragleave", (event) => {
  if (!photoStage.contains(event.relatedTarget)) photoStage.classList.remove("is-dragging");
});
photoStage.addEventListener("drop", (event) => {
  const files = event.dataTransfer?.files;
  if (!files?.length) return;
  event.preventDefault();
  photoStage.classList.remove("is-dragging");
  if (activeRequest) return;
  if (files.length !== 1) {
    showError("每次请选择一张照片。");
    return;
  }
  photoInput.value = "";
  selectPhoto(files[0]);
});

photoPreview.addEventListener("load", () => {
  if (originalUrl && photoPreview.getAttribute("src") === originalUrl) {
    originalSize.textContent = `${photoPreview.naturalWidth} × ${photoPreview.naturalHeight} 像素`;
  }
});
photoPreview.addEventListener("error", () => {
  if (originalUrl && photoPreview.getAttribute("src") === originalUrl) {
    setPhoto(null);
    photoInput.value = "";
    showError("无法打开这张照片，请重新选择。");
  } else {
    showPhoto(false);
    get("view-switch").hidden = true;
    showError("测量标注无法显示，仍可下载结果记录。");
  }
});
originalView.addEventListener("click", () => showPhoto(false));
overlayView.addEventListener("click", () => showPhoto(true));

function imageBase64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.addEventListener("load", () => {
      const encoded = reader.result.split(",", 2)[1];
      if (encoded) resolve(encoded);
      else reject(new Error("照片内容为空，请重新选择。"));
    });
    reader.addEventListener("error", () => reject(new Error("读取照片失败，请重新选择。")));
    reader.readAsDataURL(file);
  });
}

function showResult(payload, description) {
  const ok = payload.status === "ok";
  const height = ok ? payload.height_cm.toFixed(2) : "";
  const overlay = typeof payload.overlay_data_url === "string"
    && /^data:image\/(png|jpeg|webp);base64,/i.test(payload.overlay_data_url);
  result = { ...payload, overlay_data_url: overlay ? payload.overlay_data_url : null };
  resultPanel.dataset.status = payload.status;
  get("result-status").textContent = ok ? "测量完成" : "未能测量";
  get("height-result").hidden = !ok;
  get("height-value").textContent = height;
  get("result-object").textContent = ok ? description : "";
  get("rejection").hidden = ok;
  get("rejection-reason").textContent = ok ? "" : (payload.reason || "照片中缺少可用于测高的证据。");
  const suggestion = get("result-suggestion");
  suggestion.textContent = ok ? "" : (payload.suggestion || "");
  suggestion.hidden = !suggestion.textContent;
  get("download-json").disabled = !payload.record;
  get("download-csv").disabled = typeof payload.heights_csv !== "string";
  resultPanel.hidden = false;
  get("view-switch").hidden = !overlay;
  showPhoto(overlay);
  announcement.textContent = ok ? `测量完成，待测物高度 ${height} 厘米。` : "未能测量。请查看测量结果。";
}

function download(data, filename, type) {
  const url = URL.createObjectURL(new Blob([data], { type }));
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

get("download-json").addEventListener("click", () => {
  if (result?.record) download(JSON.stringify(result.record, null, 2) + "\n", "run.json", "application/json");
});
get("download-csv").addEventListener("click", () => {
  if (typeof result?.heights_csv === "string") download(result.heights_csv, "heights.csv", "text/csv;charset=utf-8");
});

form.addEventListener("input", () => {
  clearResult();
  showError("");
});
form.addEventListener("reset", () => {
  activeRequest?.abort();
  activeRequest = null;
  setBusy(false);
  photoInput.value = "";
  setPhoto(null);
  showError("");
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (activeRequest) return;
  clearResult();
  showError("");
  if (!photoFile) {
    showError("请先选择一张照片。");
    photoInput.focus();
    return;
  }

  const reference = referenceInput.value.trim();
  const target = targetInput.value.trim();
  const height = heightInput.valueAsNumber;
  if (!reference || !target) {
    showError("请输入参考物和待测物的描述。");
    (reference ? targetInput : referenceInput).focus();
    return;
  }
  if (!Number.isFinite(height) || height <= 0) {
    showError("请输入大于零的参考物实测高度，单位为厘米。");
    heightInput.focus();
    return;
  }

  const request = new AbortController();
  activeRequest = request;
  setBusy(true);
  try {
    const encoded = await imageBase64(photoFile);
    if (request !== activeRequest) return;
    const response = await fetch("/api/measure", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image_base64: encoded, reference, target, reference_height_cm: height }),
      signal: request.signal,
    });
    const payload = await response.json().catch(() => null);
    if (request !== activeRequest) return;
    if (!response.ok) throw new Error(payload?.error || "测量请求失败，请重试。");
    if (!payload || !["ok", "rejected"].includes(payload.status)
      || (payload.status === "ok" && (!Number.isFinite(payload.height_cm) || payload.height_cm <= 0))) {
      throw new Error("测量服务返回的结果不完整，请重试。");
    }
    showResult(payload, target);
  } catch (error) {
    if (request === activeRequest) {
      showError(error instanceof TypeError ? "无法连接本地测量服务，请重试。" : error.message);
    }
  } finally {
    if (request === activeRequest) {
      activeRequest = null;
      setBusy(false);
    }
  }
});
