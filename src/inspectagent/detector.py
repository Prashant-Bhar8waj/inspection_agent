"""The 8-bit YOLO11n detector from the edge-defect-detector project, run with ONNX Runtime on the CPU."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from . import NAMES


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> list[int]:
    """Greedy non-maximum suppression: keep the best box, drop the ones that overlap it, repeat."""
    order = np.argsort(-scores)
    keep = []
    while len(order):
        best, rest = order[0], order[1:]
        keep.append(int(best))
        order = rest[iou(boxes[best], boxes[rest]) <= iou_thr]
    return keep


def iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """IoU of one box (x1, y1, x2, y2) with each row of boxes."""
    x1 = np.maximum(box[0], boxes[:, 0]); y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2]); y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    return inter / (area(box) + area(boxes) - inter + 1e-9)


class Detector:
    def __init__(self, onnx_path: Path, threads: int = 4):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def __call__(self, image_path: Path, min_score: float = 0.25) -> list[dict]:
        """Findings of one board, best score first: id, type, score and box in pixels."""
        gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        x = np.repeat((gray.astype(np.float32) / 255.0)[None, None], 3, axis=1)
        pred = self.session.run(None, {self.input_name: x})[0][0].T          # (8400, 4 + classes)
        cls = pred[:, 4:].argmax(axis=1)
        score = pred[np.arange(len(cls)), 4 + cls]
        ok = score >= min_score
        pred, cls, score = pred[ok], cls[ok], score[ok]
        boxes = np.stack([pred[:, 0] - pred[:, 2] / 2, pred[:, 1] - pred[:, 3] / 2,
                          pred[:, 0] + pred[:, 2] / 2, pred[:, 1] + pred[:, 3] / 2], axis=1)
        rows = []
        for c in np.unique(cls):
            idx = np.flatnonzero(cls == c)
            for k in nms(boxes[idx], score[idx], 0.5):
                rows.append((float(score[idx[k]]), int(c), boxes[idx[k]]))
        rows.sort(key=lambda r: -r[0])
        return [{"id": i + 1, "type": NAMES[c], "score": round(s, 2), "box": [int(round(v)) for v in b]}
                for i, (s, c, b) in enumerate(rows)]
