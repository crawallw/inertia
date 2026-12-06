"""NumPy inference for the inertia camera CNN (trained offline with PyTorch).

The checkpoint `inertia.weights.npz` holds float32 tensors with batch norm already folded into
the convolutions, plus a JSON `meta` string describing preprocessing and the layer layout.
"""

import ctypes
import json
import os
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


# Adapted from the template's participants/pretrained_policy.py (_limit_blas_threads).
def limit_blas_threads() -> bool:
    """Run NumPy's bundled OpenBLAS on one thread.

    The official worker imports NumPy before the policy and sets no environment variables, so
    OPENBLAS_NUM_THREADS is too late. Left alone, OpenBLAS starts one thread per core and our small
    matrix products fight over a shared machine: practice timed out at 102 ms on the second step.
    """
    mode = getattr(os, "RTLD_NOLOAD", None)
    if mode is None:
        return False
    libs = Path(np.__file__).resolve().parents[1] / "numpy.libs"
    for pattern, symbol in (("libscipy_openblas64_*.so*", "scipy_openblas_set_num_threads64_"),
                            ("libscipy_openblas*.so*", "scipy_openblas_set_num_threads"),
                            ("libopenblas64_*.so*", "openblas_set_num_threads64_"),
                            ("libopenblas*.so*", "openblas_set_num_threads")):
        for library in libs.glob(pattern):
            try:
                setter = getattr(ctypes.CDLL(str(library), mode=mode), symbol)
            except (OSError, AttributeError):
                continue
            setter.argtypes = (ctypes.c_int,)
            setter.restype = None
            setter(1)
            return True
    return False

CHECKPOINT = "inertia.weights.npz"
FORMAT = "inertia-cnn-v1"


def load_checkpoint(path: Path) -> tuple[dict, dict]:
    if not path.is_file():
        raise FileNotFoundError(f"stage {path.name} in the weights directory")
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["meta"]))
        weights = {key: np.ascontiguousarray(data[key], dtype=np.float32) for key in data.files if key != "meta"}
    if meta.get("format") != FORMAT:
        raise ValueError(f"expected checkpoint format {FORMAT}, got {meta.get('format')}")
    if not all(np.isfinite(w).all() for w in weights.values()):
        raise ValueError("non-finite weights in checkpoint")
    return meta, weights


class Network:
    """Conv stack (ReLU) → flatten → dense layers (ReLU) → linear output."""

    def __init__(self, meta: dict, weights: dict):
        self.meta = meta
        self.crop = meta["crop"]  # [top, bottom, left, right] in pooled pixels
        self.pool = int(meta["pool"])
        self.mean = np.asarray(meta["mean"], np.float32)
        self.inv_std = 1.0 / np.asarray(meta["std"], np.float32)
        self.convs = []
        for i, stride in enumerate(meta["strides"]):
            w = weights[f"conv{i}.weight"]  # (out, in, k, k)
            out_ch, in_ch, k, _ = w.shape
            # Patches are laid out (in, k, k) by sliding_window_view on an HWC tensor → reorder.
            self.convs.append((np.ascontiguousarray(w.reshape(out_ch, in_ch * k * k).T),
                               weights[f"conv{i}.bias"], k, int(stride)))
        self.dense = []
        i = 0
        while f"fc{i}.weight" in weights:
            self.dense.append((np.ascontiguousarray(weights[f"fc{i}.weight"].T), weights[f"fc{i}.bias"]))
            i += 1
        # PyTorch flattens CHW; we compute HWC, so permute the first dense layer's input rows once.
        c, h, w = meta["flat_chw"]
        order = np.arange(c * h * w).reshape(c, h, w).transpose(1, 2, 0).ravel()
        first_w, first_b = self.dense[0]
        extra = first_w.shape[0] - c * h * w
        self.dense[0] = (np.ascontiguousarray(np.r_[first_w[order], first_w[c * h * w:]]), first_b)
        self.extra_inputs = extra

    def preprocess(self, frame: np.ndarray) -> np.ndarray:
        # The model sees a 120x160 grid: 2x2-pool the 240x320 race camera, use 160x120 frames as is.
        h, w, _ = frame.shape
        p = h // 120
        if p < 1 or h != 120 * p or w != 160 * p:
            raise ValueError(f"unsupported frame shape {frame.shape}")
        top, bottom, left, right = self.crop
        # Crop before pooling, and pool by summing strided views: ~20x faster than a multi-axis mean.
        x = frame[top * p:bottom * p, left * p:right * p].astype(np.float32)
        if p == 2:
            x = (x[0::2, 0::2] + x[0::2, 1::2]) + (x[1::2, 0::2] + x[1::2, 1::2])
            scale = self.inv_std * (1.0 / (4 * 255.0))
        elif p == 1:
            scale = self.inv_std * (1.0 / 255.0)
        else:
            x = x.reshape(bottom - top, p, right - left, p, 3).sum(axis=(1, 3), dtype=np.float32)
            scale = self.inv_std * (1.0 / (p * p * 255.0))
        return x * scale - self.mean * self.inv_std

    def forward(self, frame: np.ndarray, extra=()) -> np.ndarray:
        x = self.preprocess(frame)  # HWC
        for w, b, k, s in self.convs:
            win = sliding_window_view(x, (k, k), axis=(0, 1))[::s, ::s]  # (Ho, Wo, C, k, k)
            ho, wo = win.shape[:2]
            x = win.reshape(ho * wo, -1) @ w
            x += b
            np.maximum(x, 0, out=x)
            x = x.reshape(ho, wo, -1)
        x = x.ravel()
        if self.extra_inputs:
            x = np.r_[x, np.asarray(extra, np.float32)]
        for j, (w, b) in enumerate(self.dense):
            x = x @ w + b
            if j < len(self.dense) - 1:
                np.maximum(x, 0, out=x)
        return x


class LearnedPolicy:
    def __init__(self, weights_dir: Path):
        self.blas_single_thread = limit_blas_threads()
        self.meta, weights = load_checkpoint(Path(weights_dir) / CHECKPOINT)
        self.net = Network(self.meta, weights)
        self.steer_index = int(self.meta["steer_index"])
        self.speed_index = int(self.meta["speed_index"])
        self.steer_scale = float(self.meta.get("steer_scale", 0.4))
        self.speed_scale = float(self.meta.get("speed_scale", 8.0))
        self.speed_input = bool(self.meta.get("speed_input", False))
        self.predict(np.zeros((240, 320, 3), np.uint8), 0.0)  # warm-up

    def predict(self, frame: np.ndarray, speed_mps: float) -> tuple[float, float]:
        extra = (speed_mps / self.speed_scale,) if self.speed_input else ()
        out = self.net.forward(frame, extra)
        steer = self.steer_scale * float(np.tanh(out[self.steer_index]))
        speed = self.speed_scale / (1.0 + float(np.exp(-out[self.speed_index])))
        return steer, speed
