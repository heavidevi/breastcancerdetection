"""
core/imaging.py
Stage 1.5 (mammogram lesion) inference with ONNX Runtime.

Why ONNX: TensorFlow does not fit in a 512 MB free Render instance. The Keras EfficientNet is
exported to ONNX once (see docs/STAGE1_5_HANDOFF.md) and run here with onnxruntime (small, CPU only).
Input layout (NHWC vs NCHW) and the input size are read from the ONNX file itself.
Preprocessing copies the training loader (grayscale decode, tf-style bilinear resize to 224x224,
gray copied to 3 channels, 0-255 values).
"""
import io
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def tf_bilinear_resize(a: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Resize an HxW float32 array like tf.image.resize(method="bilinear") does by default:
    half-pixel centres, NO antialiasing. (Pillow's resize antialiases when shrinking, which gives
    different pixel values for a large mammogram shrunk to 224x224.)"""
    h, w = a.shape

    def axis(out: int, inp: int):
        pos = (np.arange(out, dtype=np.float64) + 0.5) * (inp / out) - 0.5
        lo = np.floor(pos)
        frac = (pos - lo).astype(np.float32)
        return (np.clip(lo, 0, inp - 1).astype(np.int64),
                np.clip(lo + 1, 0, inp - 1).astype(np.int64), frac)

    y0, y1, fy = axis(out_h, h)
    x0, x1, fx = axis(out_w, w)
    top = a[y0][:, x0] * (1 - fx)[None, :] + a[y0][:, x1] * fx[None, :]
    bot = a[y1][:, x0] * (1 - fx)[None, :] + a[y1][:, x1] * fx[None, :]
    return (top * (1 - fy)[:, None] + bot * fy[:, None]).astype(np.float32)


class BadImage(ValueError):
    pass


class ImagingModel:
    def __init__(self, path: Path, cfg: dict):
        import onnxruntime as ort                          # lazy import, optional dependency
        self.cfg = cfg
        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        shape = inp.shape                                   # e.g. [None, 224, 224, 3] or [None, 3, 224, 224]
        if len(shape) != 4:
            raise ValueError(f"expected a 4-D image input, got shape {shape}")
        if shape[-1] == 3:
            self.layout, h, w = "NHWC", shape[1], shape[2]
        elif shape[1] == 3:
            self.layout, h, w = "NCHW", shape[2], shape[3]
        else:
            raise ValueError(f"cannot tell the channel axis from input shape {shape}")
        size = cfg.get("input_size", [224, 224])
        self.height = h if isinstance(h, int) else size[0]
        self.width = w if isinstance(w, int) else size[1]

    def _prepare(self, image_bytes: bytes) -> np.ndarray:
        """Same preprocessing as the training loader: decode as GRAYSCALE, resize to the model size
        with TensorFlow-style bilinear (no antialiasing), copy the gray channel into 3 channels,
        keep the 0-255 range (EfficientNet rescales inside the model)."""
        try:
            img = Image.open(io.BytesIO(image_bytes))
            if img.mode.startswith("I"):                       # 16-bit / 32-bit greyscale files
                raise BadImage("16-bit images are not supported. Export the mammogram as an 8-bit JPEG or PNG.")
            gray = np.asarray(img.convert("L"), dtype=np.float32)          # HxW, 0..255
        except BadImage:
            raise
        except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as e:
            raise BadImage("The uploaded file is not a readable image (use PNG or JPEG).") from e

        method = self.cfg.get("resize", "tf_bilinear")
        if method == "tf_bilinear":
            resized = tf_bilinear_resize(gray, self.height, self.width)
        elif method == "pil_bilinear":                                      # kept only for other models
            resized = np.asarray(Image.fromarray(gray.astype("uint8"), "L").resize(
                (self.width, self.height), Image.BILINEAR), dtype=np.float32)
        else:
            raise ValueError(f"unknown resize method {method!r}")

        x = np.repeat(resized[..., None], 3, axis=-1)                      # HxWx3
        mode = self.cfg.get("preprocessing", "raw_0_255")
        if mode == "rescale_0_1":
            x = x / 255.0
        elif mode == "imagenet":
            x = (x / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        elif mode != "raw_0_255":
            raise ValueError(f"unknown preprocessing mode {mode!r}")
        if self.layout == "NCHW":
            x = np.transpose(x, (2, 0, 1))
        return x[np.newaxis].astype(np.float32)

    def predict_malignant_probability(self, image_bytes: bytes) -> float:
        x = self._prepare(image_bytes)
        out = np.asarray(self.session.run(None, {self.input_name: x})[0], dtype=np.float64).reshape(-1)
        kind = self.cfg.get("output", "sigmoid")
        if kind == "sigmoid":
            p = out[0]
        elif kind == "logit":
            p = 1.0 / (1.0 + np.exp(-out[0]))
        elif kind == "softmax":
            p = out[int(self.cfg.get("malignant_index", 1))]
        else:
            raise ValueError(f"unknown output kind {kind!r}")
        return float(p)
