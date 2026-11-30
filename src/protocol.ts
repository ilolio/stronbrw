export type Backend = "wasm" | "webgpu";

export interface Detection {
  classId: number;
  score: number;
  /** Pixel coordinates in the source image: [x1, y1, x2, y2]. */
  box: [number, number, number, number];
}

export interface Timings {
  preprocessMs: number;
  inferenceMs: number;
  nmsMs: number;
}

export type WorkerRequest =
  | { type: "init"; backend: Backend; modelUrl: string }
  | { type: "run"; id: number; bitmap: ImageBitmap };

export type WorkerResponse =
  | { type: "ready"; backend: Backend; loadMs: number; threads: number }
  | { type: "result"; id: number; detections: Detection[]; timings: Timings }
  | { type: "error"; id?: number; stage: "init" | "run"; message: string };
