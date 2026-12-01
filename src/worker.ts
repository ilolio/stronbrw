import * as ort from "onnxruntime-web";
import ortMjsUrl from "onnxruntime-web/ort-wasm-simd-threaded.jsep.mjs?url";
import ortWasmUrl from "onnxruntime-web/ort-wasm-simd-threaded.jsep.wasm?url";
import { labels } from "./labels";
import { multiclassNms } from "./nms";
import type { Backend, WorkerRequest, WorkerResponse } from "./protocol";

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
  const image = session.inputMetadata.find((m) => m.name === "image");
  const expected = [1, INPUT_SIZE, INPUT_SIZE, 3];
  if (!image?.isTensor || image.shape.length !== 4 || image.shape.some((d, i) => d !== expected[i])) {
    const got = image?.isTensor ? `[${image.shape.join(", ")}]` : "なし";
    throw new Error(`モデルの入力 image の形状が想定と異なります (期待: [${expected.join(", ")}], 実際: ${got})。モデルファイルとアプリのバージョンが一致していません`);
  }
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

  // NHWC: the model input was changed from NCHW so WebGPU skips a full-resolution layout transpose.
  const plane = INPUT_SIZE * INPUT_SIZE;
  const out = new Float32Array(3 * plane);
  for (let i = 0; i < plane; i++) {
    const p = i * 4;
    const q = i * 3;
    out[q] = (data[p] / 255 - MEAN[0]) / STD[0];
    out[q + 1] = (data[p + 1] / 255 - MEAN[1]) / STD[1];
    out[q + 2] = (data[p + 2] / 255 - MEAN[2]) / STD[2];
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
    image: new ort.Tensor("float32", input, [1, INPUT_SIZE, INPUT_SIZE, 3]),
    scale_factor: new ort.Tensor("float32", new Float32Array([INPUT_SIZE / h, INPUT_SIZE / w]), [1, 2]),
  };
  const outputs = await session.run(feeds);

  const boxes = outputs.boxes;
  const scores = outputs.scores;
  if (!boxes || !scores) {
    throw new Error(`モデルの出力に boxes / scores がありません (出力: ${session.outputNames.join(", ")})`);
  }
  const numAnchors = boxes.dims[1];
  const numClasses = scores.dims[1];
  if (boxes.dims.length !== 3 || boxes.dims[2] !== 4 || scores.dims.length !== 3 || scores.dims[2] !== numAnchors) {
    throw new Error(`想定外の出力形状です: boxes [${boxes.dims.join(", ")}], scores [${scores.dims.join(", ")}]`);
  }
  if (numClasses !== labels.length) {
    throw new Error(`モデルのクラス数 ${numClasses} がラベル定義の ${labels.length} と一致しません`);
  }
  const boxData = (await boxes.getData()) as Float32Array;
  const scoreData = (await scores.getData()) as Float32Array;
  for (const t of Object.values(outputs)) t.dispose();
  const t2 = performance.now();

  const detections = multiclassNms(boxData, scoreData, numClasses, numAnchors);
  for (const d of detections) {
    d.box = [
      Math.max(0, Math.min(w, d.box[0])),
      Math.max(0, Math.min(h, d.box[1])),
      Math.max(0, Math.min(w, d.box[2])),
      Math.max(0, Math.min(h, d.box[3])),
    ];
  }
  const t3 = performance.now();

  post({ type: "result", id, detections, timings: { preprocessMs: t1 - t0, inferenceMs: t2 - t1, nmsMs: t3 - t2 } });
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
