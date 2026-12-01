import "./style.css";
import type { PDFDocumentProxy } from "pdfjs-dist";
import { labelOf, labels } from "./labels";
import { openPdf, renderPdfPage } from "./pdf";
import { filterDetections } from "./postprocess";
import type { Backend, Detection, Timings, WorkerRequest, WorkerResponse } from "./protocol";

// Imported as a Vite asset so the file name carries a content hash. With a fixed URL, a browser could
// pair freshly deployed JS with a stale cached model whose input layout no longer matches.
import modelAssetUrl from "../models/pp_doclayout_s.onnx?url";

const MODEL_URL = new URL(modelAssetUrl, document.baseURI).toString();
const SAMPLE_URL = new URL("samples/sample-page.jpg", document.baseURI).toString();

function $<T extends HTMLElement>(id: string): T {
  const el = document.getElementById(id);
  if (!el) throw new Error(`Element #${id} not found`);
  return el as T;
}

const el = {
  fileInput: $<HTMLInputElement>("file-input"),
  sampleBtn: $<HTMLButtonElement>("sample-btn"),
  sourceInfo: $("source-info"),
  backend: $<HTMLSelectElement>("backend"),
  modelStatus: $("model-status"),
  timings: $("timings"),
  threshold: $<HTMLInputElement>("threshold"),
  thresholdVal: $<HTMLOutputElement>("threshold-val"),
  crossNms: $<HTMLInputElement>("cross-nms"),
  crossIou: $<HTMLInputElement>("cross-iou"),
  crossIouVal: $<HTMLOutputElement>("cross-iou-val"),
  showLabels: $<HTMLInputElement>("show-labels"),
  labelJa: $<HTMLInputElement>("label-ja"),
  fillAlpha: $<HTMLInputElement>("fill-alpha"),
  fillAlphaVal: $<HTMLOutputElement>("fill-alpha-val"),
  legend: $("legend"),
  pager: $("pager"),
  prevPage: $<HTMLButtonElement>("prev-page"),
  nextPage: $<HTMLButtonElement>("next-page"),
  pageLabel: $("page-label"),
  actualSize: $<HTMLInputElement>("actual-size"),
  exportJson: $<HTMLButtonElement>("export-json"),
  exportPng: $<HTMLButtonElement>("export-png"),
  error: $("error"),
  viewer: $("viewer"),
  placeholder: $("placeholder"),
  canvas: $<HTMLCanvasElement>("canvas"),
  busy: $("busy"),
  hoverInfo: $("hover-info"),
  resultCount: $("result-count"),
  resultBody: $("result-body"),
};

interface Source {
  name: string;
  pdf: PDFDocumentProxy | null;
  pageCount: number;
  page: number;
}

const state = {
  backend: "wasm" as Backend,
  modelReady: false,
  source: null as Source | null,
  bitmap: null as ImageBitmap | null,
  raw: null as Detection[] | null,
  timings: null as Timings | null,
  visible: [] as Detection[],
  hidden: new Set<number>(),
  hover: -1,
  runSeq: 0,
};

const worker = new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });

function send(msg: WorkerRequest, transfer: Transferable[] = []) {
  worker.postMessage(msg, transfer);
}

function showError(message: string | null) {
  el.error.hidden = !message;
  el.error.textContent = message ?? "";
}

function setTimings(rows: Array<[string, string]>) {
  el.timings.replaceChildren(
    ...rows.flatMap(([k, v]) => {
      const dt = document.createElement("dt");
      dt.textContent = k;
      const dd = document.createElement("dd");
      dd.textContent = v;
      return [dt, dd];
    }),
  );
}

// ---------- model ----------

// Results from a previous backend or run must not stay on screen as if they came from the current one.
function clearResults() {
  state.raw = null;
  state.timings = null;
  applyFilters();
}

function initModel(backend: Backend) {
  state.backend = backend;
  state.modelReady = false;
  clearResults();
  el.modelStatus.textContent = `モデルを読み込み中 (${backend})…`;
  setTimings([]);
  send({ type: "init", backend, modelUrl: MODEL_URL });
}

let modelLoadMs = 0;

worker.onmessage = (ev: MessageEvent<WorkerResponse>) => {
  const msg = ev.data;
  if (msg.type === "ready") {
    state.modelReady = true;
    modelLoadMs = msg.loadMs;
    const threads = msg.backend === "wasm" ? ` / ${msg.threads} スレッド` : "";
    el.modelStatus.textContent = `読み込み完了: ${msg.backend}${threads}`;
    setTimings([["モデル読み込み", `${msg.loadMs.toFixed(0)} ms`]]);
    if (state.bitmap) void runInference();
    return;
  }
  if (msg.type === "result") {
    if (msg.id !== state.runSeq) return;
    el.busy.hidden = true;
    state.raw = msg.detections;
    state.timings = msg.timings;
    setTimings([
      ["モデル読み込み", `${modelLoadMs.toFixed(0)} ms`],
      ["前処理", `${msg.timings.preprocessMs.toFixed(1)} ms`],
      ["推論", `${msg.timings.inferenceMs.toFixed(1)} ms`],
      ["NMS", `${msg.timings.nmsMs.toFixed(1)} ms`],
    ]);
    applyFilters();
    return;
  }
  // error
  if (msg.stage === "run" && msg.id !== state.runSeq) return;
  el.busy.hidden = true;
  clearResults();
  if (msg.stage === "init") {
    el.modelStatus.textContent = `読み込み失敗 (${state.backend})`;
    showError(`モデルの初期化に失敗しました (${state.backend}): ${msg.message}`);
  } else {
    showError(`推論に失敗しました: ${msg.message}`);
  }
};

worker.onerror = (ev) => {
  el.busy.hidden = true;
  showError(`推論ワーカーでエラーが発生しました: ${ev.message || "詳細不明"}`);
};

async function runInference() {
  if (!state.bitmap || !state.modelReady) return;
  showError(null);
  const id = ++state.runSeq;
  el.busy.hidden = false;
  // The display keeps its own bitmap; the worker gets a transferable copy.
  const copy = await createImageBitmap(state.bitmap);
  send({ type: "run", id, bitmap: copy }, [copy]);
}

// ---------- input ----------

async function loadBitmap(bitmap: ImageBitmap) {
  state.bitmap?.close();
  state.bitmap = bitmap;
  state.raw = null;
  state.visible = [];
  state.hover = -1;
  el.placeholder.hidden = true;
  el.canvas.hidden = false;
  el.canvas.width = bitmap.width;
  el.canvas.height = bitmap.height;
  draw();
  renderTable();
  renderLegend();
  updateSourceInfo();
  await runInference();
}

function updateSourceInfo() {
  const s = state.source;
  if (!s || !state.bitmap) {
    el.sourceInfo.textContent = "";
    return;
  }
  const page = s.pdf ? ` / ${s.page}/${s.pageCount} ページ` : "";
  el.sourceInfo.textContent = `${s.name}${page} (${state.bitmap.width}×${state.bitmap.height}px)`;
  el.pager.hidden = !s.pdf;
  if (s.pdf) {
    el.pageLabel.textContent = `${s.page} / ${s.pageCount}`;
    el.prevPage.disabled = s.page <= 1;
    el.nextPage.disabled = s.page >= s.pageCount;
  }
}

async function loadFile(file: File) {
  showError(null);
  try {
    const isPdf = file.type === "application/pdf" || file.name.toLowerCase().endsWith(".pdf");
    if (isPdf) {
      const pdf = await openPdf(await file.arrayBuffer());
      void state.source?.pdf?.loadingTask.destroy();
      state.source = { name: file.name, pdf, pageCount: pdf.numPages, page: 1 };
      await loadBitmap(await renderPdfPage(pdf, 1));
    } else {
      if (!file.type.startsWith("image/")) throw new Error(`対応していないファイル形式です: ${file.type || file.name}`);
      const bitmap = await createImageBitmap(file);
      void state.source?.pdf?.loadingTask.destroy();
      state.source = { name: file.name, pdf: null, pageCount: 1, page: 1 };
      await loadBitmap(bitmap);
    }
  } catch (err) {
    showError(`ファイルを読み込めませんでした (${file.name}): ${err instanceof Error ? err.message : String(err)}`);
  }
}

async function loadSample() {
  showError(null);
  try {
    const res = await fetch(SAMPLE_URL);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const blob = await res.blob();
    await loadFile(new File([blob], "sample-page.jpg", { type: blob.type || "image/jpeg" }));
  } catch (err) {
    showError(`サンプル画像を取得できませんでした: ${err instanceof Error ? err.message : String(err)}`);
  }
}

async function gotoPage(delta: number) {
  const s = state.source;
  if (!s?.pdf) return;
  const next = s.page + delta;
  if (next < 1 || next > s.pageCount) return;
  s.page = next;
  try {
    await loadBitmap(await renderPdfPage(s.pdf, next));
  } catch (err) {
    showError(`PDF の ${next} ページを描画できませんでした: ${err instanceof Error ? err.message : String(err)}`);
  }
}

// ---------- filtering & rendering ----------

function filterOptions() {
  return {
    scoreThreshold: Number(el.threshold.value),
    crossClassNms: el.crossNms.checked,
    crossClassIou: Number(el.crossIou.value),
  };
}

function applyFilters() {
  el.thresholdVal.value = Number(el.threshold.value).toFixed(2);
  el.crossIouVal.value = Number(el.crossIou.value).toFixed(2);
  el.fillAlphaVal.value = Number(el.fillAlpha.value).toFixed(2);
  el.crossIou.disabled = !el.crossNms.checked;
  state.visible = state.raw ? filterDetections(state.raw, filterOptions()) : [];
  state.hover = -1;
  draw();
  renderLegend();
  renderTable();
  const ready = state.raw !== null;
  el.exportJson.disabled = !ready;
  el.exportPng.disabled = !ready;
}

function labelText(classId: number): string {
  const info = labelOf(classId);
  return el.labelJa.checked ? info.ja : info.name;
}

function shown(): Array<[Detection, number]> {
  return state.visible.map((d, i) => [d, i] as [Detection, number]).filter(([d]) => !state.hidden.has(d.classId));
}

function draw() {
  const bmp = state.bitmap;
  if (!bmp) return;
  const ctx = el.canvas.getContext("2d");
  if (!ctx) throw new Error("表示用の 2D コンテキストを取得できません");
  ctx.clearRect(0, 0, bmp.width, bmp.height);
  ctx.drawImage(bmp, 0, 0);

  const unit = Math.max(bmp.width, bmp.height) / 1000;
  const lineWidth = Math.max(1.5, 2 * unit);
  const fontSize = Math.max(11, Math.round(13 * unit));
  const fillAlpha = Number(el.fillAlpha.value);
  ctx.font = `600 ${fontSize}px system-ui, sans-serif`;
  ctx.textBaseline = "top";

  for (const [d, i] of shown()) {
    const [x1, y1, x2, y2] = d.box;
    const color = labelOf(d.classId).color;
    const dimmed = state.hover >= 0 && state.hover !== i;
    ctx.globalAlpha = dimmed ? 0.25 : 1;
    if (fillAlpha > 0) {
      ctx.save();
      ctx.globalAlpha *= fillAlpha;
      ctx.fillStyle = color;
      ctx.fillRect(x1, y1, x2 - x1, y2 - y1);
      ctx.restore();
    }
    ctx.strokeStyle = color;
    ctx.lineWidth = state.hover === i ? lineWidth * 2 : lineWidth;
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

    if (el.showLabels.checked) {
      const text = `${labelText(d.classId)} ${d.score.toFixed(2)}`;
      const pad = Math.round(fontSize * 0.25);
      const tw = ctx.measureText(text).width + pad * 2;
      const th = fontSize + pad * 2;
      const ty = y1 - th >= 0 ? y1 - th : y1;
      const tx = Math.max(0, Math.min(x1, bmp.width - tw));
      ctx.fillStyle = color;
      ctx.fillRect(tx, ty, tw, th);
      ctx.fillStyle = "#fff";
      ctx.fillText(text, tx + pad, ty + pad);
    }
  }
  ctx.globalAlpha = 1;
}

function renderLegend() {
  const counts = new Map<number, number>();
  for (const d of state.visible) counts.set(d.classId, (counts.get(d.classId) ?? 0) + 1);
  if (counts.size === 0) {
    const li = document.createElement("li");
    li.className = "empty";
    li.textContent = state.raw ? "閾値以上の検出はありません" : "未実行";
    el.legend.replaceChildren(li);
    return;
  }
  const items = labels
    .filter((l) => counts.has(l.id))
    .map((l) => {
      const li = document.createElement("li");
      const cb = document.createElement("input");
      cb.type = "checkbox";
      cb.checked = !state.hidden.has(l.id);
      cb.addEventListener("change", () => {
        if (cb.checked) state.hidden.delete(l.id);
        else state.hidden.add(l.id);
        state.hover = -1;
        draw();
        renderTable();
      });
      const sw = document.createElement("span");
      sw.className = "swatch";
      sw.style.background = l.color;
      const name = document.createElement("span");
      name.className = "name";
      name.textContent = `${l.ja} (${l.name})`;
      const count = document.createElement("span");
      count.className = "count";
      count.textContent = String(counts.get(l.id));
      const label = document.createElement("label");
      label.className = "check";
      label.style.flex = "1";
      label.append(cb, sw, name);
      li.append(label, count);
      return li;
    });
  el.legend.replaceChildren(...items);
}

function renderTable() {
  const rows = shown().map(([d, i], n) => {
    const tr = document.createElement("tr");
    tr.dataset.index = String(i);
    const info = labelOf(d.classId);
    const cells = [String(n + 1), "", d.score.toFixed(3), ...d.box.map((v) => v.toFixed(0))];
    cells.forEach((text, c) => {
      const td = document.createElement("td");
      if (c === 1) {
        const sw = document.createElement("span");
        sw.className = "swatch";
        sw.style.background = info.color;
        td.append(sw, `${info.ja} (${info.name})`);
      } else {
        td.textContent = text;
      }
      tr.append(td);
    });
    tr.addEventListener("mouseenter", () => setHover(i));
    tr.addEventListener("mouseleave", () => setHover(-1));
    return tr;
  });
  el.resultBody.replaceChildren(...rows);
  el.resultCount.textContent = state.raw ? `(${rows.length} 件)` : "";
}

function setHover(index: number) {
  if (state.hover === index) return;
  state.hover = index;
  draw();
  for (const tr of el.resultBody.querySelectorAll<HTMLTableRowElement>("tr")) {
    tr.classList.toggle("active", Number(tr.dataset.index) === index);
  }
  const d = state.visible[index];
  el.hoverInfo.textContent = d
    ? `${labelOf(d.classId).ja} (${labelOf(d.classId).name})  スコア ${d.score.toFixed(3)}  [${d.box.map((v) => v.toFixed(0)).join(", ")}]  ${(d.box[2] - d.box[0]).toFixed(0)}×${(d.box[3] - d.box[1]).toFixed(0)}px`
    : "";
}

el.canvas.addEventListener("mousemove", (ev) => {
  const rect = el.canvas.getBoundingClientRect();
  const x = ((ev.clientX - rect.left) * el.canvas.width) / rect.width;
  const y = ((ev.clientY - rect.top) * el.canvas.height) / rect.height;
  // The smallest containing box wins so nested regions (e.g. a title inside a table area) stay reachable.
  let best = -1;
  let bestArea = Infinity;
  for (const [d, i] of shown()) {
    const [x1, y1, x2, y2] = d.box;
    if (x >= x1 && x <= x2 && y >= y1 && y <= y2) {
      const area = (x2 - x1) * (y2 - y1);
      if (area < bestArea) {
        bestArea = area;
        best = i;
      }
    }
  }
  setHover(best);
  if (best >= 0) {
    el.resultBody.querySelector(`tr[data-index="${best}"]`)?.scrollIntoView({ block: "nearest" });
  }
});
el.canvas.addEventListener("mouseleave", () => setHover(-1));

// ---------- export ----------

function baseName(): string {
  const s = state.source;
  if (!s) return "result";
  const stem = s.name.replace(/\.[^.]+$/, "");
  return s.pdf ? `${stem}_p${s.page}` : stem;
}

function download(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

el.exportJson.addEventListener("click", () => {
  const s = state.source;
  const bmp = state.bitmap;
  if (!s || !bmp) return;
  const round = (v: number) => Math.round(v * 10) / 10;
  const payload = {
    model: "PP-DocLayout-S",
    source: s.name,
    page: s.pdf ? s.page : null,
    width: bmp.width,
    height: bmp.height,
    backend: state.backend,
    settings: filterOptions(),
    timings_ms: state.timings,
    detections: shown().map(([d]) => ({
      label: labelOf(d.classId).name,
      label_ja: labelOf(d.classId).ja,
      class_id: d.classId,
      score: Math.round(d.score * 10000) / 10000,
      bbox: d.box.map(round),
    })),
  };
  download(new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" }), `${baseName()}_layout.json`);
});

el.exportPng.addEventListener("click", () => {
  const prev = state.hover;
  state.hover = -1;
  draw();
  el.canvas.toBlob((blob) => {
    state.hover = prev;
    draw();
    if (!blob) {
      showError("PNG の生成に失敗しました (canvas.toBlob が null を返しました)");
      return;
    }
    download(blob, `${baseName()}_layout.png`);
  }, "image/png");
});

// ---------- wiring ----------

el.fileInput.addEventListener("change", () => {
  const f = el.fileInput.files?.[0];
  if (f) void loadFile(f);
  el.fileInput.value = "";
});
el.sampleBtn.addEventListener("click", () => void loadSample());
el.backend.addEventListener("change", () => initModel(el.backend.value as Backend));
for (const input of [el.threshold, el.crossNms, el.crossIou]) input.addEventListener("input", applyFilters);
for (const input of [el.showLabels, el.labelJa, el.fillAlpha]) {
  input.addEventListener("input", () => {
    el.fillAlphaVal.value = Number(el.fillAlpha.value).toFixed(2);
    draw();
  });
}
el.labelJa.addEventListener("input", renderLegend);
el.actualSize.addEventListener("change", () => el.viewer.classList.toggle("actual", el.actualSize.checked));
el.prevPage.addEventListener("click", () => void gotoPage(-1));
el.nextPage.addEventListener("click", () => void gotoPage(1));

el.viewer.addEventListener("dragover", (ev) => {
  ev.preventDefault();
  el.viewer.classList.add("dragover");
});
el.viewer.addEventListener("dragleave", () => el.viewer.classList.remove("dragover"));
el.viewer.addEventListener("drop", (ev) => {
  ev.preventDefault();
  el.viewer.classList.remove("dragover");
  const f = ev.dataTransfer?.files[0];
  if (f) void loadFile(f);
});
window.addEventListener("paste", (ev) => {
  const item = [...(ev.clipboardData?.items ?? [])].find((i) => i.kind === "file");
  const f = item?.getAsFile();
  if (f) void loadFile(new File([f], f.name || "clipboard.png", { type: f.type }));
});

if (!("gpu" in navigator)) {
  const opt = el.backend.querySelector<HTMLOptionElement>('option[value="webgpu"]');
  if (opt) {
    opt.disabled = true;
    opt.textContent = "WebGPU (このブラウザは非対応)";
  }
}

applyFilters();
initModel("wasm");
void loadSample();
