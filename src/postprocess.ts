import type { Detection } from "./protocol";

export function iou(a: Detection["box"], b: Detection["box"]): number {
  const ix = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
  const iy = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const inter = ix * iy;
  const union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
  return union > 0 ? inter / union : 0;
}

/**
 * The model's built-in NMS is per class, so the same region can survive with two labels.
 * This removes lower-scoring boxes that overlap a higher-scoring box of a different class.
 */
export function crossClassNms(dets: Detection[], iouThreshold: number): Detection[] {
  const sorted = [...dets].sort((a, b) => b.score - a.score);
  const kept: Detection[] = [];
  for (const d of sorted) {
    if (kept.every((k) => k.classId === d.classId || iou(k.box, d.box) <= iouThreshold)) kept.push(d);
  }
  return kept;
}

export interface FilterOptions {
  scoreThreshold: number;
  crossClassNms: boolean;
  crossClassIou: number;
}

export function filterDetections(dets: Detection[], opt: FilterOptions): Detection[] {
  let out = dets.filter((d) => d.score >= opt.scoreThreshold);
  if (opt.crossClassNms) out = crossClassNms(out, opt.crossClassIou);
  // Reading-ish order: top to bottom, then left to right.
  return out.sort((a, b) => a.box[1] - b.box[1] || a.box[0] - b.box[0]);
}
