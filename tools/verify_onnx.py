"""Compares the converted ONNX model against Paddle Inference on one image.

Usage: python verify_onnx.py <paddle_model_dir> <onnx_path> <image_path>
Run with the venv created by convert_model.sh.
"""
import sys

import numpy as np
import onnxruntime as ort
import paddle.inference as pi
from PIL import Image

model_dir, onnx_path, img_path = sys.argv[1:4]

img = Image.open(img_path).convert("RGB")
w, h = img.size
x = np.asarray(img.resize((480, 480), Image.BICUBIC), dtype=np.float32) / 255.0
x = (x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
x = x.transpose(2, 0, 1)[None].astype(np.float32)
scale_factor = np.array([[480 / h, 480 / w]], dtype=np.float32)

onnx_out, _ = ort.InferenceSession(onnx_path).run(None, {"image": x, "scale_factor": scale_factor})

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

if onnx_out.shape != paddle_out.shape:
    sys.exit(f"Shape mismatch: onnx {onnx_out.shape} vs paddle {paddle_out.shape}")
diff = float(np.abs(onnx_out - paddle_out).max())
print(f"detections: {len(onnx_out)}  max abs diff: {diff:.6g}")
if diff > 1e-3:
    sys.exit("ONNX output differs from Paddle output")
