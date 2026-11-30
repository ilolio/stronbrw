import type { Detection } from "./protocol";

// Same values as the NonMaxSuppression node that tools/prepare_web_model.py cuts off (it prints them).
// keepTopK comes from keep_top_k in the model's inference.yml.
const IOU_THRESHOLD = Math.fround(0.6);
const SCORE_THRESHOLD = Math.fround(0.025);
const MAX_PER_CLASS = 1000;
const KEEP_TOP_K = 100;

/** IoU with the same rules as ONNX Runtime's CPU NonMaxSuppression (zero-area boxes never suppress). */
function iouAt(b: Float32Array, i: number, j: number): number {
  const ax1 = Math.min(b[i * 4], b[i * 4 + 2]);
  const ay1 = Math.min(b[i * 4 + 1], b[i * 4 + 3]);
  const ax2 = Math.max(b[i * 4], b[i * 4 + 2]);
  const ay2 = Math.max(b[i * 4 + 1], b[i * 4 + 3]);
  const bx1 = Math.min(b[j * 4], b[j * 4 + 2]);
  const by1 = Math.min(b[j * 4 + 1], b[j * 4 + 3]);
  const bx2 = Math.max(b[j * 4], b[j * 4 + 2]);
  const by2 = Math.max(b[j * 4 + 1], b[j * 4 + 3]);
  const areaA = (ax2 - ax1) * (ay2 - ay1);
  const areaB = (bx2 - bx1) * (by2 - by1);
  if (areaA <= 0 || areaB <= 0) return 0;
  const iw = Math.min(ax2, bx2) - Math.max(ax1, bx1);
  const ih = Math.min(ay2, by2) - Math.max(ay1, by1);
  if (iw <= 0 || ih <= 0) return 0;
  const inter = iw * ih;
  return inter / (areaA + areaB - inter);
}

/**
 * Per-class NMS followed by a global top-k, equivalent to the post-processing that was in the
 * exported graph (multiclass_nms3).
 * @param boxes [A, 4] as x1, y1, x2, y2 in source-image pixels
 * @param scores [C, A] class-major
 */
export function multiclassNms(
  boxes: Float32Array,
  scores: Float32Array,
  numClasses: number,
  numAnchors: number,
): Detection[] {
  const selected: Detection[] = [];
  for (let c = 0; c < numClasses; c++) {
    const base = c * numAnchors;
    const candidates: number[] = [];
    for (let a = 0; a < numAnchors; a++) if (scores[base + a] > SCORE_THRESHOLD) candidates.push(a);
    candidates.sort((x, y) => scores[base + y] - scores[base + x] || x - y);

    const kept: number[] = [];
    for (const a of candidates) {
      if (kept.length >= MAX_PER_CLASS) break;
      if (kept.every((k) => iouAt(boxes, k, a) <= IOU_THRESHOLD)) kept.push(a);
    }
    for (const a of kept) {
      selected.push({
        classId: c,
        score: scores[base + a],
        box: [boxes[a * 4], boxes[a * 4 + 1], boxes[a * 4 + 2], boxes[a * 4 + 3]],
      });
    }
  }
  selected.sort((x, y) => y.score - x.score);
  return selected.slice(0, KEEP_TOP_K);
}
