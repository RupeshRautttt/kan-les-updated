"use strict";

const $ = (id) => document.getElementById(id);
const stage = $("stage");
const preview = $("preview");
const video = $("video");
const canvas = $("overlay");
const ctx = canvas.getContext("2d");
const fileInput = $("file");
const linesList = $("lines");

const state = {
  mode: "photo",
  lines: [],
  active: -1,
  stream: null,
  live: false,
  inFlight: false,
  timer: null,
  started: 0,
  page: null,
  hasConfidence: false,
  statusReady: false,
  engine: "",
  lastBlob: null,
};

/* ---------------------------------------------------------------- helpers */

const fmtMs = (ms) => (ms >= 1000 ? `${(ms / 1000).toFixed(2)} s` : `${Math.round(ms)} ms`);
const say = (text, tone = "info") => {
  const el = $("message");
  el.textContent = text;
  el.style.color = tone === "error" ? "var(--clay)" : "";
};

let toastTimer = null;
function toast(text, tone = "info") {
  const el = $("toast");
  el.textContent = text;
  el.classList.toggle("is-error", tone === "error");
  el.classList.add("is-visible");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove("is-visible"), 4200);
}

function roundRect(context, x, y, w, h, r) {
  const radius = Math.max(0, Math.min(r, w / 2, h / 2));
  context.beginPath();
  context.moveTo(x + radius, y);
  context.arcTo(x + w, y, x + w, y + h, radius);
  context.arcTo(x + w, y + h, x, y + h, radius);
  context.arcTo(x, y + h, x, y, radius);
  context.arcTo(x, y, x + w, y, radius);
  context.closePath();
}

/* ----------------------------------------------------------------- status */

async function loadStatus() {
  try {
    const response = await fetch("/api/status");
    const data = await response.json();
    state.statusReady = data.state === "ready";
    renderStatus(data);
  } catch {
    const pill = $("model-status");
    pill.classList.remove("is-ready", "is-loading");
    pill.classList.add("is-error");
    $("status-text").textContent = "Server unreachable";
  }
  setTimeout(loadStatus, state.statusReady ? 45000 : 4000);
}

function renderStatus(s) {
  const pill = $("model-status");
  const label = $("status-text");
  const engines = s.engines || [];
  pill.classList.remove("is-loading", "is-ready", "is-error");

  const handwriting = engines.some((engine) => engine.id === "indicocr");
  const translator = s.translator && s.translator.state;
  const compact = window.innerWidth <= 760;
  let full = "Models ready";

  if (!engines.length) {
    pill.classList.add(s.state === "error" ? "is-error" : "is-loading");
    full = s.state === "error" ? "Model unavailable" : "Warming up models…";
  } else {
    pill.classList.add("is-ready");
    if (!handwriting) full = "Printed text ready · handwriting loading";
    else if (translator === "error") full = "Text only · translation down";
    else if (translator !== "ready") full = "Loading translation…";
  }

  label.textContent = compact
    ? { "Models ready": "Ready", "Printed text ready · handwriting loading": "Loading…" }[full] || full
    : full;
  pill.title = full;

  state.engine =
    s.default_engine || (engines[0] && engines[0].id) || "";
}

/* ------------------------------------------------------------ staged image */

function setMedia(blob) {
  stopCamera();
  const url = URL.createObjectURL(blob);
  preview.onload = () => {
    URL.revokeObjectURL(url);
    state.page = { width: preview.naturalWidth, height: preview.naturalHeight };
    drawOverlay();
  };
  preview.src = url;
  preview.hidden = false;
  stage.dataset.empty = "false";
  $("dropzone").hidden = true;
  $("reset").hidden = false;
}

function resetStage() {
  stopCamera();
  state.lines = [];
  state.active = -1;
  state.page = null;
  preview.hidden = true;
  preview.removeAttribute("src");
  stage.dataset.empty = "true";
  $("dropzone").hidden = false;
  $("reset").hidden = true;
  $("copy").disabled = true;
  $("download").disabled = true;
  $("count").textContent = "No pages read yet";
  $("timings").textContent = "OCR — · EN —";
  linesList.replaceChildren(emptyLines());
  state.lastBlob = null;
  $("compare").disabled = true;
  $("comparison").hidden = true;
  $("comparison-rows").replaceChildren();
  drawOverlay();
  say("Ready when you are.");
}

function emptyLines() {
  const item = document.createElement("li");
  item.className = "empty-lines";
  item.innerHTML =
    '<span class="empty-lines-mark" aria-hidden="true">ಅ</span>' +
    "<strong>Kannada and English, side by side.</strong>" +
    "<p>Every passage the model finds appears here. Hover a line to see where it sits on the page.</p>";
  return item;
}

function chooseFile(file) {
  if (!file) return;
  if (!file.type || !file.type.startsWith("image/")) {
    toast("That file is not an image.", "error");
    return;
  }
  setMode("photo");
  setMedia(file);
  run(file, false);
}

/* ------------------------------------------------------------------ camera */

async function startCamera() {
  try {
    state.stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: "environment" }, width: { ideal: 1920 } },
      audio: false,
    });
    video.srcObject = state.stream;
    video.hidden = false;
    preview.hidden = true;
    stage.dataset.empty = "false";
    $("dropzone").hidden = true;
    $("reset").hidden = false;
    await video.play();
    state.live = true;
    liveLoop();
  } catch {
    toast("Camera unavailable. Live mode needs localhost or HTTPS and camera permission.", "error");
    setMode("photo");
  }
}

function stopCamera() {
  state.live = false;
  if (state.stream) state.stream.getTracks().forEach((track) => track.stop());
  state.stream = null;
  video.srcObject = null;
  video.hidden = true;
}

function liveLoop() {
  if (!state.live) return;
  if (document.hidden || state.inFlight) {
    setTimeout(liveLoop, 260);
    return;
  }
  const width = Math.min(video.videoWidth || 0, 1280);
  if (!width) {
    setTimeout(liveLoop, 200);
    return;
  }
  const scale = width / video.videoWidth;
  const frame = document.createElement("canvas");
  frame.width = width;
  frame.height = Math.round(video.videoHeight * scale);
  frame.getContext("2d").drawImage(video, 0, 0, frame.width, frame.height);
  state.page = { width: frame.width, height: frame.height };
  frame.toBlob(
    (blob) => {
      if (blob) run(blob, true).finally(() => setTimeout(liveLoop, 280));
    },
    "image/jpeg",
    0.86,
  );
}

function setMode(mode) {
  state.mode = mode;
  $("segmented").dataset.mode = mode;
  document.querySelectorAll(".seg").forEach((button) => {
    const active = button.dataset.mode === mode;
    button.classList.toggle("is-active", active);
    button.setAttribute("aria-selected", String(active));
  });
  if (mode === "camera") startCamera();
  else stopCamera();
}

/* --------------------------------------------------------------- inference */

function setBusy(busy) {
  const panel = $("busy");
  panel.hidden = !busy;
  clearInterval(state.timer);
  if (busy) {
    state.started = performance.now();
    $("elapsed").textContent = "0.0 s";
    state.timer = setInterval(() => {
      $("elapsed").textContent = `${((performance.now() - state.started) / 1000).toFixed(1)} s`;
    }, 100);
    say("Working…");
  }
}

async function run(blob, live) {
  if (state.inFlight) return;
  state.inFlight = true;
  state.lastBlob = blob;
  const sub = document.querySelector(".busy-sub");
  if (sub) {
    sub.textContent =
      state.engine === "indicocr"
        ? "layout → handwriting recognition → translation · a full page can take a few minutes on CPU"
        : "layout → recognition → translation";
  }
  setBusy(true);
  try {
    const body = new FormData();
    body.append("image", blob, live ? "frame.jpg" : "page.png");
    body.append("engine", state.engine || "");
    body.append("contrast", String($("contrast").checked));
    body.append("live", String(Boolean(live)));

    const response = await fetch("/api/process", { method: "POST", body });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.error || `Request failed (${response.status}).`);
    render(data);
  } catch (error) {
    say(error.message, "error");
    toast(error.message, "error");
  } finally {
    state.inFlight = false;
    setBusy(false);
  }
}

function render(data) {
  state.lines = data.lines || [];
  state.active = -1;
  state.hasConfidence = Boolean(data.has_confidence);
  state.page = { width: data.width, height: data.height };

  const count = state.lines.length;
  $("count").textContent = count
    ? `${count} passage${count === 1 ? "" : "s"} · ${data.engine_label || data.engine}`
    : "No passages found";
  $("timings").textContent = `OCR ${fmtMs(data.ocr_ms)} · EN ${fmtMs(data.translation_ms)}`;
  $("copy").disabled = count === 0;
  $("download").disabled = count === 0;
  $("compare").disabled = count === 0;

  if (count) {
    say(`${count} passage${count === 1 ? "" : "s"} transcribed from ${data.engine_label || data.engine}.`);
  } else {
    say("No Kannada text was detected. Try a sharper, closer photo.", "error");
  }
  if (data.translation_error) {
    toast("Translation is unavailable right now. The Kannada text is still shown.", "error");
  }

  renderLines();
  drawOverlay();
}

function renderLines() {
  if (!state.lines.length) {
    linesList.replaceChildren(emptyLines());
    return;
  }
  const items = state.lines.map((line, index) => {
    const item = document.createElement("li");
    item.className = "line";
    item.dataset.index = String(index);
    item.tabIndex = 0;

    const number = document.createElement("span");
    number.className = "line-index";
    number.textContent = String(index + 1).padStart(2, "0");

    const body = document.createElement("div");
    const kannada = document.createElement("p");
    kannada.className = "line-kn";
    kannada.lang = "kn";
    kannada.textContent = line.text;

    const english = document.createElement("p");
    english.className = "line-en";
    english.textContent = line.translation || "Translation unavailable.";
    if (!line.translation) english.classList.add("is-muted");

    const meta = document.createElement("div");
    meta.className = "line-meta";
    if (line.label && line.label !== "text") {
      const tag = document.createElement("span");
      tag.className = "tag";
      tag.textContent = line.label;
      meta.append(tag);
    }
    if (state.hasConfidence && line.confidence > 0) {
      const conf = document.createElement("span");
      conf.className = "tag tag--conf";
      conf.textContent = `${Math.round(line.confidence)}% match`;
      meta.append(conf);
    }
    if (meta.childElementCount) body.append(meta);

    body.prepend(english);
    body.prepend(kannada);
    item.append(number, body);
    return item;
  });
  linesList.replaceChildren(...items);
}

function setActive(index) {
  state.active = index;
  linesList.querySelectorAll(".line").forEach((item) => {
    item.classList.toggle("is-active", Number(item.dataset.index) === index);
  });
  drawOverlay();
}

/* ----------------------------------------------------------------- overlay */

function drawOverlay() {
  const rect = stage.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.max(1, Math.round(rect.width * dpr));
  canvas.height = Math.max(1, Math.round(rect.height * dpr));
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, rect.width, rect.height);

  const media = state.live ? video : preview;
  const width = (state.page && state.page.width) || media.naturalWidth || media.videoWidth || 0;
  const height = (state.page && state.page.height) || media.naturalHeight || media.videoHeight || 0;
  if (!width || !height || !state.lines.length) return;

  const scale = Math.min(rect.width / width, rect.height / height);
  const offsetX = (rect.width - width * scale) / 2;
  const offsetY = (rect.height - height * scale) / 2;

  state.lines.forEach((line, index) => {
    const [x, y, w, h] = line.box;
    const X = offsetX + x * scale;
    const Y = offsetY + y * scale;
    const W = Math.max(2, w * scale);
    const H = Math.max(2, h * scale);
    const active = index === state.active;

    roundRect(ctx, X, Y, W, H, Math.min(6, H / 2));
    ctx.fillStyle = active ? "rgba(232, 193, 115, 0.22)" : "rgba(232, 193, 115, 0.06)";
    ctx.fill();
    ctx.lineWidth = active ? 2 : 1.25;
    ctx.strokeStyle = active ? "#f6dfab" : "rgba(232, 193, 115, 0.55)";
    ctx.stroke();

    if (!active) return;
    const label = line.translation || line.text;
    if (!label) return;
    const text = label.length > 46 ? `${label.slice(0, 46)}…` : label;
    ctx.font = "600 11.5px Inter, system-ui, sans-serif";
    const chipWidth = Math.min(rect.width - 8, ctx.measureText(text).width + 16);
    const chipHeight = 22;
    const chipX = Math.min(Math.max(4, X), Math.max(4, rect.width - chipWidth - 4));
    const chipY = Y - chipHeight - 5 > 4 ? Y - chipHeight - 5 : Y + H + 5;
    roundRect(ctx, chipX, chipY, chipWidth, chipHeight, 6);
    ctx.fillStyle = "#f6e6c4";
    ctx.fill();
    ctx.fillStyle = "#12251f";
    ctx.textBaseline = "middle";
    ctx.fillText(text, chipX + 8, chipY + chipHeight / 2 + 0.5);
  });
}

/* --------------------------------------------------------------- wiring up */

$("dropzone").addEventListener("click", () => fileInput.click());
$("reset").addEventListener("click", () => {
  resetStage();
  setMode("photo");
});
fileInput.addEventListener("change", () => {
  chooseFile(fileInput.files && fileInput.files[0]);
  fileInput.value = "";
});

document.querySelectorAll(".seg").forEach((button) => {
  button.addEventListener("click", () => setMode(button.dataset.mode));
});

["dragenter", "dragover"].forEach((type) =>
  stage.addEventListener(type, (event) => {
    event.preventDefault();
    stage.classList.add("is-dragging");
  }),
);
["dragleave", "dragend"].forEach((type) =>
  stage.addEventListener(type, () => stage.classList.remove("is-dragging")),
);
stage.addEventListener("drop", (event) => {
  event.preventDefault();
  stage.classList.remove("is-dragging");
  const file = event.dataTransfer && event.dataTransfer.files && event.dataTransfer.files[0];
  chooseFile(file);
});

window.addEventListener("paste", (event) => {
  const items = event.clipboardData && event.clipboardData.items;
  if (!items) return;
  for (const item of items) {
    if (item.type.startsWith("image/")) {
      chooseFile(item.getAsFile());
      break;
    }
  }
});

linesList.addEventListener("mouseover", (event) => {
  const item = event.target.closest(".line");
  if (item) setActive(Number(item.dataset.index));
});
linesList.addEventListener("mouseleave", () => setActive(-1));
linesList.addEventListener("focusin", (event) => {
  const item = event.target.closest(".line");
  if (item) setActive(Number(item.dataset.index));
});

const contrast = $("contrast");
contrast.checked = localStorage.getItem("kl.contrast") === "1";
contrast.addEventListener("change", () => {
  localStorage.setItem("kl.contrast", contrast.checked ? "1" : "0");
});

$("compare").addEventListener("click", async () => {
  if (!state.lastBlob) return;
  const button = $("compare");
  const label = button.textContent;
  button.disabled = true;
  button.textContent = "Running…";
  try {
    const body = new FormData();
    body.append("image", state.lastBlob, "page.png");
    const response = await fetch("/api/compare", { method: "POST", body });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.error || `Comparison failed (${response.status}).`);
    renderComparison(data.engines || []);
    say("Compared every available engine on this page.");
  } catch (error) {
    toast(error.message, "error");
  } finally {
    button.textContent = label;
    button.disabled = state.lines.length === 0;
  }
});

$("comparison-close").addEventListener("click", () => {
  $("comparison").hidden = true;
});

function renderComparison(rows) {
  const section = $("comparison");
  const container = $("comparison-rows");
  container.replaceChildren();
  if (!rows.length) {
    section.hidden = true;
    return;
  }
  rows.forEach((row) => {
    const item = document.createElement("article");
    item.className = "comparison-row";

    const head = document.createElement("div");
    head.className = "comparison-row-head";
    const name = document.createElement("strong");
    name.textContent = row.label || row.engine;
    const meta = document.createElement("span");
    meta.className = "mono";
    const parts = [fmtMs(row.ocr_ms)];
    if (row.confidence != null) parts.push(`${row.confidence}% conf`);
    if (row.family === "ml") parts.push("ML");
    meta.textContent = parts.join(" · ");
    head.append(name, meta);

    const text = document.createElement("p");
    text.className = "comparison-text";
    if (row.error) {
      text.classList.add("is-error");
      text.textContent = row.error;
    } else {
      text.textContent = row.text || "No text returned.";
    }

    item.append(head, text);
    container.append(item);
  });
  section.hidden = false;
}

$("copy").addEventListener("click", async () => {
  const text = state.lines
    .map((line) => `${line.text}\n${line.translation || "—"}`)
    .join("\n\n");
  try {
    await navigator.clipboard.writeText(text);
    toast("Copied Kannada and English.");
  } catch {
    toast("Clipboard is blocked in this browser.", "error");
  }
});

$("download").addEventListener("click", () => {
  const text = state.lines.map((line) => `${line.text}\t${line.translation || ""}`).join("\n");
  const url = URL.createObjectURL(new Blob([text], { type: "text/plain;charset=utf-8" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = "kannada-lens.txt";
  link.click();
  URL.revokeObjectURL(url);
});

document.addEventListener("keydown", (event) => {
  if (event.key === "Escape") {
    if (state.mode === "camera") setMode("photo");
    else setActive(-1);
  }
});

window.addEventListener("beforeunload", stopCamera);
new ResizeObserver(() => drawOverlay()).observe(stage);

loadStatus();
drawOverlay();
