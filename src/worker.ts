import * as ort from "onnxruntime-web";
import ortMjsUrl from "onnxruntime-web/ort-wasm-simd-threaded.jsep.mjs?url";
import ortWasmUrl from "onnxruntime-web/ort-wasm-simd-threaded.jsep.wasm?url";
import type { Backend, Detection, WorkerRequest, WorkerResponse } from "./protocol";

const INPUT_SIZE = 480;
const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];

let session: ort.InferenceSession | null = null;

function post(msg: WorkerResponse) {
  (self as unknown as Worker).postMessage(msg);
}

async function init(backend: Backend, modelUrl: string) {
  const start = performance.now();
  // Multithreaded WASM needs SharedArrayBuffer, which browsers only expose on cross-origin isolated pages.
  const threads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
  ort.env.wasm.numThreads = threads;
  // ORT spawns its pthread workers from the runtime's .mjs URL. Without an explicit path it would use
  // this bundled worker script, whose message handler would swallow the pthread start-up messages.
  ort.env.wasm.wasmPaths = { mjs: ortMjsUrl, wasm: ortWasmUrl };

  if (backend === "webgpu" && !("gpu" in navigator)) {
    throw new Error("このブラウザは WebGPU に対応していません (navigator.gpu がありません)");
  }

  const res = await fetch(modelUrl);
  if (!res.ok) throw new Error(`モデルの取得に失敗しました: ${modelUrl} (HTTP ${res.status})`);
  const bytes = new Uint8Array(await res.arrayBuffer());

  session?.release();
  session = null;
  session = await ort.InferenceSession.create(bytes, {
    executionProviders: [backend],
    graphOptimizationLevel: "all",
  });
  post({ type: "ready", backend, loadMs: performance.now() - start, threads });
}

function preprocess(bitmap: ImageBitmap): Float32Array {
  const canvas = new OffscreenCanvas(INPUT_SIZE, INPUT_SIZE);
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) throw new Error("OffscreenCanvas 2D コンテキストを取得できません");
  // Transparent pixels would otherwise read back as black.
  ctx.fillStyle = "#fff";
  ctx.fillRect(0, 0, INPUT_SIZE, INPUT_SIZE);
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  // The model was trained with keep_ratio=false, so the page is stretched to a square.
  ctx.drawImage(bitmap, 0, 0, INPUT_SIZE, INPUT_SIZE);
  const { data } = ctx.getImageData(0, 0, INPUT_SIZE, INPUT_SIZE);

  const plane = INPUT_SIZE * INPUT_SIZE;
  const out = new Float32Array(3 * plane);
  for (let i = 0; i < plane; i++) {
    const p = i * 4;
    out[i] = (data[p] / 255 - MEAN[0]) / STD[0];
    out[plane + i] = (data[p + 1] / 255 - MEAN[1]) / STD[1];
    out[2 * plane + i] = (data[p + 2] / 255 - MEAN[2]) / STD[2];
  }
  return out;
}

async function run(id: number, bitmap: ImageBitmap) {
  if (!session) throw new Error("モデルが読み込まれていません");
  const { width: w, height: h } = bitmap;

  const t0 = performance.now();
  const input = preprocess(bitmap);
  bitmap.close();
  const t1 = performance.now();

  const feeds = {
    image: new ort.Tensor("float32", input, [1, 3, INPUT_SIZE, INPUT_SIZE]),
    scale_factor: new ort.Tensor("float32", new Float32Array([INPUT_SIZE / h, INPUT_SIZE / w]), [1, 2]),
  };
  const outputs = await session.run(feeds);
  const t2 = performance.now();

  // Output rows are [class_id, score, x1, y1, x2, y2] in source-image pixels (NMS is inside the graph).
  const boxes = outputs[session.outputNames[0]];
  if (boxes.dims.length !== 2 || boxes.dims[1] !== 6) {
    throw new Error(`想定外の出力形状です: [${boxes.dims.join(", ")}] (期待値: [N, 6])`);
  }
  const data = boxes.data as Float32Array;
  const detections: Detection[] = [];
  for (let i = 0; i < boxes.dims[0]; i++) {
    const r = i * 6;
    const classId = Math.round(data[r]);
    const score = data[r + 1];
    if (classId < 0 || score <= 0) continue;
    detections.push({
      classId,
      score,
      box: [
        Math.max(0, Math.min(w, data[r + 2])),
        Math.max(0, Math.min(h, data[r + 3])),
        Math.max(0, Math.min(w, data[r + 4])),
        Math.max(0, Math.min(h, data[r + 5])),
      ],
    });
  }
  for (const t of Object.values(outputs)) t.dispose();

  post({ type: "result", id, detections, timings: { preprocessMs: t1 - t0, inferenceMs: t2 - t1 } });
}

self.onmessage = async (ev: MessageEvent<WorkerRequest>) => {
  const msg = ev.data;
  try {
    if (msg.type === "init") await init(msg.backend, msg.modelUrl);
    else await run(msg.id, msg.bitmap);
  } catch (err) {
    post({
      type: "error",
      id: msg.type === "run" ? msg.id : undefined,
      stage: msg.type === "init" ? "init" : "run",
      message: err instanceof Error ? err.message : String(err),
    });
  }
};
