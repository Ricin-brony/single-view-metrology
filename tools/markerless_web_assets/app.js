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
const modeField = get("measurement-modes");
const sampleSelect = get("sample-select");
const annotationLayer = get("annotation-layer");
const loupe = get("annotation-loupe");
const loupeImage = get("loupe-image");
const pointNames = [
  "水平矩形第一个角（建议从左上开始）", "顺时针第二个角", "顺时针第三个角", "顺时针第四个角",
  "参考物底点（支撑面）", "参考物顶点", "待测物底点（同一支撑面）", "待测物顶点",
];
const modes = {
  aruco: { endpoint: "/api/measure/aruco", description: "拍清同一支撑面上的两件直立物体和全部 8 张纸标。", gallery: "ArUco 演示照片" },
  manual: { endpoint: "/api/measure/manual", description: "在照片上标出水平矩形和两件物体的顶脚。", gallery: "人工标注演示照片" },
  markerless: { endpoint: "/api/measure", description: "用位置和外观描述区分同一支撑面上的两个物体。", gallery: "无标记演示照片" },
};

let photoFile = null;
let originalUrl = null;
let result = null;
let activeRequest = null;
let activeSample = null;
let mode = "aruco";
let points = [];
let keyboardPoint = [0.5, 0.5];
let pointerPoint = null;
let loupeEnabled = false;
const samples = new Map();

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
  updateAnnotation();
}

function clearResult() {
  result = null;
  announcement.textContent = "";
  resultPanel.hidden = true;
  get("view-switch").hidden = true;
  showPhoto(false);
}

function setBusy(busy, message = "正在计算高度…") {
  fields.disabled = busy;
  modeField.disabled = busy && activeRequest?.kind !== "sample";
  measureButton.disabled = busy;
  photoInput.disabled = busy;
  changePhoto.disabled = busy;
  sampleSelect.disabled = busy;
  form.setAttribute("aria-busy", String(busy));
  get("busy-message").textContent = message;
  busyStatus.hidden = !busy;
  updateAnnotation();
}

function setPhoto(file, sample = null) {
  if (originalUrl) URL.revokeObjectURL(originalUrl);
  photoFile = file;
  activeSample = sample;
  originalUrl = file ? URL.createObjectURL(file) : null;
  points = [];
  keyboardPoint = [0.5, 0.5];
  pointerPoint = null;
  sampleSelect.value = sample?.id || "";
  const description = get("sample-description");
  const truth = Number.isFinite(sample?.truth_height_cm) ? `对照值 ${sample.truth_height_cm} cm` : "";
  description.textContent = [sample?.description, truth].filter(Boolean).join(" · ");
  description.hidden = !description.textContent;
  uploadState.hidden = Boolean(file);
  photoFooter.hidden = !file;
  photoInput.tabIndex = file ? -1 : 0;
  get("file-name").textContent = file?.name || "";
  originalSize.textContent = "";
  clearResult();
}

function selectPhoto(file, sample = null) {
  if (file.type && !/^image\/(jpeg|png|webp)$/i.test(file.type)) {
    setPhoto(null);
    photoInput.value = "";
    showError("请选择 JPEG、PNG 或 WebP 格式的照片。");
    return;
  }
  if (file.size > 16 * 1024 * 1024) {
    showError("照片超过 16 MiB，请缩小后再试。");
    sampleSelect.value = activeSample?.id || "";
    photoInput.value = "";
    return;
  }
  showError("");
  setPhoto(file, sample);
}

function updateMode(value) {
  if (mode !== value && activeRequest?.kind === "sample") {
    activeRequest.controller.abort();
    activeRequest = null;
    setBusy(false);
  }
  mode = value;
  if (activeSample && activeSample.mode !== value) {
    photoInput.value = "";
    heightInput.value = "";
    referenceInput.value = "";
    targetInput.value = "";
    setPhoto(null);
  }
  modeField.querySelector(`input[value="${value}"]`).checked = true;
  get("mode-description").textContent = modes[value].description;
  renderSampleList();
  const markerless = value === "markerless";
  get("reference-field").hidden = !markerless;
  get("target-field").hidden = !markerless;
  referenceInput.disabled = !markerless;
  targetInput.disabled = !markerless;
  referenceInput.required = markerless;
  targetInput.required = markerless;
  get("aruco-guide").hidden = value !== "aruco";
  get("annotation-controls").hidden = value !== "manual";
  clearResult();
  showError("");
}

modeField.addEventListener("change", (event) => {
  if (event.target.name === "mode" && activeRequest?.kind !== "measurement") updateMode(event.target.value);
});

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
  updateAnnotation();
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

function visibleRaster() {
  const { left, top, width, height } = photoPreview.getBoundingClientRect();
  if (!photoPreview.naturalWidth || !photoPreview.naturalHeight || !width || !height) return null;
  const scale = Math.min(width / photoPreview.naturalWidth, height / photoPreview.naturalHeight);
  const rasterWidth = photoPreview.naturalWidth * scale;
  const rasterHeight = photoPreview.naturalHeight * scale;
  return {
    left: left + (width - rasterWidth) / 2,
    top: top + (height - rasterHeight) / 2,
    width: rasterWidth,
    height: rasterHeight,
  };
}

function canPlacePoints() {
  return mode === "manual" && originalUrl && photoPreview.getAttribute("src") === originalUrl;
}

function drawLoupe() {
  const point = pointerPoint || (document.activeElement === photoStage ? keyboardPoint : null);
  const raster = loupeEnabled && canPlacePoints() && points.length < pointNames.length && visibleRaster();
  loupe.hidden = !(point && raster);
  if (loupe.hidden) return;
  const [u, v] = point;
  const width = raster.width * 2;
  const height = raster.height * 2;
  if (loupeImage.getAttribute("src") !== originalUrl) loupeImage.src = originalUrl;
  loupe.classList.toggle("loupe-right", u < 0.5);
  loupeImage.style.width = `${width}px`;
  loupeImage.style.height = `${height}px`;
  loupeImage.style.transform = `translate(${-u * width}px, ${-v * height}px)`;
}

function drawAnnotations() {
  drawLoupe();
  if (annotationLayer.hidden) return;
  const raster = visibleRaster();
  const stage = photoStage.getBoundingClientRect();
  const context = annotationLayer.getContext("2d");
  if (!raster || !context) return;
  const scale = window.devicePixelRatio || 1;
  const width = Math.round(stage.width * scale);
  const height = Math.round(stage.height * scale);
  if (annotationLayer.width !== width || annotationLayer.height !== height) {
    annotationLayer.width = width;
    annotationLayer.height = height;
  }
  context.setTransform(scale, 0, 0, scale, 0, 0);
  context.clearRect(0, 0, stage.width, stage.height);
  const pixel = ([u, v]) => [raster.left - stage.left + u * raster.width, raster.top - stage.top + v * raster.height];
  const boardColor = "#ffd464";
  const referenceColor = "#83ed8b";
  const targetColor = "#79e4ff";

  function line(coordinates, color, close = false) {
    if (coordinates.length < 2) return;
    context.beginPath();
    context.moveTo(...pixel(coordinates[0]));
    for (const point of coordinates.slice(1)) context.lineTo(...pixel(point));
    if (close) context.closePath();
    context.strokeStyle = "#14231d";
    context.lineWidth = 4;
    context.stroke();
    context.strokeStyle = color;
    context.lineWidth = 2;
    context.stroke();
  }

  line(points.slice(0, 4), boardColor, points.length >= 4);
  line(points.slice(4, 6), referenceColor);
  line(points.slice(6, 8), targetColor);
  for (const [index, point] of points.entries()) {
    const [x, y] = pixel(point);
    context.fillStyle = index < 4 ? boardColor : index < 6 ? referenceColor : targetColor;
    context.strokeStyle = "#14231d";
    context.lineWidth = 2;
    context.beginPath();
    context.arc(x, y, 8, 0, Math.PI * 2);
    context.fill();
    context.stroke();
    context.fillStyle = "#14231d";
    context.font = "bold 10px system-ui, sans-serif";
    context.textAlign = "center";
    context.textBaseline = "middle";
    context.fillText(String(index + 1), x, y);
  }
  if (document.activeElement === photoStage && points.length < pointNames.length) {
    const [x, y] = pixel(keyboardPoint);
    context.beginPath();
    context.moveTo(x - 11, y);
    context.lineTo(x + 11, y);
    context.moveTo(x, y - 11);
    context.lineTo(x, y + 11);
    context.strokeStyle = "#14231d";
    context.lineWidth = 4;
    context.stroke();
    context.strokeStyle = "#ffffff";
    context.lineWidth = 2;
    context.stroke();
  }
}

function updateAnnotation() {
  const visible = Boolean(canPlacePoints());
  annotationLayer.hidden = !visible;
  photoStage.classList.toggle("is-annotating", visible && points.length < pointNames.length);
  if (visible) {
    photoStage.tabIndex = 0;
    photoStage.setAttribute("aria-label", "照片标注区");
    photoStage.setAttribute("aria-describedby", "annotation-step annotation-keys");
  } else {
    photoStage.removeAttribute("tabindex");
    photoStage.removeAttribute("aria-label");
    photoStage.removeAttribute("aria-describedby");
  }
  const next = pointNames[points.length];
  const prompt = get("annotation-step");
  prompt.hidden = mode !== "manual";
  prompt.textContent = !photoFile ? "先选择照片再标注。"
    : next ? `${points.length + 1} / 8 · ${next}` : "8 个点已标注，可以测量。";
  get("undo-point").disabled = !points.length || Boolean(activeRequest);
  get("clear-points").disabled = !points.length || Boolean(activeRequest);
  get("toggle-loupe").disabled = !photoFile || Boolean(activeRequest);
  drawAnnotations();
}

function addPoint(point) {
  if (!canPlacePoints() || activeRequest || points.length >= pointNames.length) return;
  points.push(point);
  keyboardPoint = point;
  clearResult();
  showError("");
}

function undoPoint() {
  if (activeRequest || !points.length) return;
  keyboardPoint = points.pop();
  clearResult();
  showError("");
}

photoStage.addEventListener("click", (event) => {
  if (event.target !== photoPreview || !canPlacePoints()) return;
  const raster = visibleRaster();
  if (!raster) return;
  const u = (event.clientX - raster.left) / raster.width;
  const v = (event.clientY - raster.top) / raster.height;
  if (u >= 0 && u <= 1 && v >= 0 && v <= 1) addPoint([u, v]);
});

photoStage.addEventListener("pointermove", (event) => {
  if (!loupeEnabled) return;
  const raster = visibleRaster();
  if (!raster) return;
  const u = (event.clientX - raster.left) / raster.width;
  const v = (event.clientY - raster.top) / raster.height;
  pointerPoint = u >= 0 && u <= 1 && v >= 0 && v <= 1 ? [u, v] : null;
  drawLoupe();
});
photoStage.addEventListener("pointerleave", () => {
  pointerPoint = null;
  drawLoupe();
});

photoStage.addEventListener("keydown", (event) => {
  if (event.target !== photoStage || !canPlacePoints() || activeRequest) return;
  if (event.key === "Backspace") {
    event.preventDefault();
    undoPoint();
    return;
  }
  if (event.key === "Enter" || event.key === " ") {
    event.preventDefault();
    addPoint(keyboardPoint);
    return;
  }
  const movement = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[event.key];
  const raster = visibleRaster();
  if (!movement || !raster) return;
  event.preventDefault();
  pointerPoint = null;
  if (event.ctrlKey && points.length) {
    const nudged = points.at(-1).map((value, index) => {
      const imagePixels = index === 0 ? photoPreview.naturalWidth : photoPreview.naturalHeight;
      return Math.max(0, Math.min(1, value + movement[index] / imagePixels));
    });
    points[points.length - 1] = nudged;
    keyboardPoint = nudged;
    clearResult();
    showError("");
    return;
  }
  const pixels = event.shiftKey ? 12 : 1;
  keyboardPoint = keyboardPoint.map((value, index) => {
    const span = index === 0 ? raster.width : raster.height;
    return Math.max(0, Math.min(1, value + pixels * movement[index] / span));
  });
  drawAnnotations();
});

get("undo-point").addEventListener("click", undoPoint);
get("toggle-loupe").addEventListener("click", () => {
  loupeEnabled = !loupeEnabled;
  get("toggle-loupe").setAttribute("aria-pressed", String(loupeEnabled));
  drawLoupe();
});
get("clear-points").addEventListener("click", () => {
  points = [];
  keyboardPoint = [0.5, 0.5];
  clearResult();
  showError("");
});
photoStage.addEventListener("focus", drawAnnotations);
photoStage.addEventListener("blur", drawAnnotations);
new ResizeObserver(drawAnnotations).observe(photoStage);

function renderSampleList() {
  const items = [...samples.values()].filter((sample) => sample.mode === mode);
  sampleSelect.replaceChildren(new Option("选择一个样例", ""),
    ...items.map((sample) => new Option(sample.title, sample.id)));
  sampleSelect.value = activeSample?.id || "";
  const label = get("sample-label");
  label.textContent = modes[mode].gallery;
  label.hidden = !items.length;
  sampleSelect.hidden = !items.length;
  get("sample-empty").hidden = Boolean(items.length);
  get("sample-picker").hidden = !samples.size;
}

async function loadSampleList() {
  const response = await fetch("/api/samples");
  if (!response.ok) return;
  const catalog = await response.json();
  if (!Array.isArray(catalog.samples)) return;
  for (const sample of catalog.samples) {
    if (!sample || typeof sample.id !== "string" || typeof sample.title !== "string"
        || !Object.hasOwn(modes, sample.mode) || samples.has(sample.id)) continue;
    samples.set(sample.id, sample);
  }
  renderSampleList();
}

sampleSelect.addEventListener("change", async () => {
  const sample = samples.get(sampleSelect.value);
  if (!sample || activeRequest || sample.mode !== mode) {
    sampleSelect.value = activeSample?.id || "";
    return;
  }
  showError("");
  const request = { kind: "sample", controller: new AbortController() };
  activeRequest = request;
  setBusy(true, "正在载入演示照片…");
  try {
    const response = await fetch(`/samples/${encodeURIComponent(sample.id)}`, { signal: request.controller.signal });
    if (!response.ok) throw new Error("无法载入这张演示照片。");
    const blob = await response.blob();
    if (request !== activeRequest || sample.mode !== mode) return;
    heightInput.value = Number.isFinite(sample.reference_height_cm) ? sample.reference_height_cm : "";
    referenceInput.value = typeof sample.reference === "string" ? sample.reference : "";
    targetInput.value = typeof sample.target === "string" ? sample.target : "";
    photoInput.value = "";
    selectPhoto(new File([blob], sample.title, { type: blob.type }), sample);
  } catch (error) {
    if (request === activeRequest) {
      sampleSelect.value = activeSample?.id || "";
      showError(error.message);
    }
  } finally {
    if (request === activeRequest) {
      activeRequest = null;
      setBusy(false);
    }
  }
});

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
  const comparison = get("result-comparison");
  const truth = activeSample?.truth_height_cm;
  comparison.hidden = !ok || !Number.isFinite(truth);
  comparison.textContent = comparison.hidden ? "" : `对照 ${truth} cm，绝对误差 ${Math.abs(payload.height_cm - truth).toFixed(2)} cm`;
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
  activeRequest?.controller.abort();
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
  if (mode === "markerless" && (!reference || !target)) {
    showError("请输入参考物和待测物的描述。");
    (reference ? targetInput : referenceInput).focus();
    return;
  }
  if (!Number.isFinite(height) || height <= 0) {
    showError("请输入大于零的参考物实测高度，单位为厘米。");
    heightInput.focus();
    return;
  }
  const fields = {};
  if (mode === "markerless") Object.assign(fields, { reference, target });
  if (mode === "manual") {
    if (points.length !== pointNames.length) {
      showError(`还需在照片上标出${pointNames[points.length]}。`);
      photoStage.focus();
      return;
    }
    fields.points = {
      board_corners: points.slice(0, 4),
      reference_base: points[4],
      reference_top: points[5],
      target_base: points[6],
      target_top: points[7],
    };
  }

  const request = { kind: "measurement", controller: new AbortController() };
  activeRequest = request;
  setBusy(true, mode === "aruco" ? "正在识别纸标并计算高度…"
    : mode === "manual" ? "正在根据标注计算高度…" : "正在检测物体并计算高度…");
  try {
    const encoded = await imageBase64(photoFile);
    if (request !== activeRequest) return;
    const response = await fetch(modes[mode].endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image_base64: encoded, reference_height_cm: height, ...fields }),
      signal: request.controller.signal,
    });
    const payload = await response.json().catch(() => null);
    if (request !== activeRequest) return;
    if (!response.ok) throw new Error(payload?.error || "测量请求失败，请重试。");
    if (!payload || !["ok", "rejected"].includes(payload.status)
      || (payload.status === "ok" && (!Number.isFinite(payload.height_cm) || payload.height_cm <= 0))) {
      throw new Error("测量服务返回的结果不完整，请重试。");
    }
    showResult(payload, mode === "markerless" ? target : "待测物");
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

updateMode("aruco");
loadSampleList().catch(() => {});
