"""Compares the web ONNX model plus the browser-side NMS against Paddle Inference on one image.

The web model ends before NMS (see prepare_web_model.py), so this script applies the same NMS as
src/nms.ts in NumPy and compares the result with the Paddle model's final output.

Usage: python verify_onnx.py <paddle_model_dir> <onnx_path> <image_path>
Run with the venv created by convert_model.sh.
"""
import sys

import numpy as np
import onnxruntime as ort
import paddle.inference as pi
from PIL import Image

IOU_THRESHOLD = np.float32(0.6)
SCORE_THRESHOLD = np.float32(0.025)
MAX_PER_CLASS = 1000
KEEP_TOP_K = 100


def iou(a, b):
    ax1, ay1, ax2, ay2 = min(a[0], a[2]), min(a[1], a[3]), max(a[0], a[2]), max(a[1], a[3])
    bx1, by1, bx2, by2 = min(b[0], b[2]), min(b[1], b[3]), max(b[0], b[2]), max(b[1], b[3])
    area_a, area_b = (ax2 - ax1) * (ay2 - ay1), (bx2 - bx1) * (by2 - by1)
    if area_a <= 0 or area_b <= 0:
        return 0.0
    iw, ih = min(ax2, bx2) - max(ax1, bx1), min(ay2, by2) - max(ay1, by1)
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return inter / (area_a + area_b - inter)


def multiclass_nms(boxes, scores):
    out = []
    for c, cls_scores in enumerate(scores):
        cand = [a for a in np.argsort(-cls_scores, kind="stable") if cls_scores[a] > SCORE_THRESHOLD]
        kept = []
        for a in cand:
            if len(kept) >= MAX_PER_CLASS:
                break
            if all(iou(boxes[k], boxes[a]) <= IOU_THRESHOLD for k in kept):
                kept.append(a)
        out += [[c, cls_scores[a], *boxes[a]] for a in kept]
    out.sort(key=lambda r: -r[1])
    return np.array(out[:KEEP_TOP_K], dtype=np.float32)


def canonical(rows):
    return rows[np.lexsort((rows[:, 2], rows[:, 1], rows[:, 0]))]


model_dir, onnx_path, img_path = sys.argv[1:4]

img = Image.open(img_path).convert("RGB")
w, h = img.size
x = np.asarray(img.resize((480, 480), Image.BICUBIC), dtype=np.float32) / 255.0
x = (x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
x = x.transpose(2, 0, 1)[None].astype(np.float32)
scale_factor = np.array([[480 / h, 480 / w]], dtype=np.float32)

# The web model takes NHWC input; Paddle takes NCHW.
x_nhwc = np.ascontiguousarray(x.transpose(0, 2, 3, 1))
boxes, scores = ort.InferenceSession(onnx_path).run(["boxes", "scores"], {"image": x_nhwc, "scale_factor": scale_factor})
web_out = multiclass_nms(boxes[0], scores[0])

cfg = pi.Config(f"{model_dir}/inference.json", f"{model_dir}/inference.pdiparams")
cfg.disable_gpu()
# The oneDNN path fails on this PIR model with "ConvertPirAttribute2RuntimeAttribute not support".
cfg.disable_mkldnn()
pred = pi.create_predictor(cfg)
for name, arr in (("image", x), ("scale_factor", scale_factor)):
    handle = pred.get_input_handle(name)
    handle.reshape(arr.shape)
    handle.copy_from_cpu(arr)
pred.run()
paddle_out = pred.get_output_handle(pred.get_output_names()[0]).copy_to_cpu()

if web_out.shape != paddle_out.shape:
    sys.exit(f"Shape mismatch: web {web_out.shape} vs paddle {paddle_out.shape}")
diff = float(np.abs(canonical(web_out) - canonical(paddle_out)).max())
print(f"detections: {len(web_out)}  max abs diff: {diff:.6g}")
if diff > 1e-3:
    sys.exit("Web model + NMS output differs from Paddle output")
