"""SCRFD face detector (InsightFace det_10g / det_500m) on ONNX Runtime.

Input: RGB uint8 image (any size). It is letterboxed (top-left aligned, zero
padded) into 640x640, normalised as (x - 127.5) / 128, NCHW. Outputs are three
strides (8, 16, 32) with 2 anchors per location: scores, box distances
(l, t, r, b) and 5 landmark offsets, all in units of the stride.
"""
from __future__ import annotations

import cv2
import numpy as np

from .runtime import make_session

INPUT_SIZE = 640
STRIDES = (8, 16, 32)
NUM_ANCHORS = 2


def nms(dets: np.ndarray, thresh: float = 0.4) -> list[int]:
    """dets: [N, 5] (x1, y1, x2, y2, score), sorted or not. Returns kept indices."""
    x1, y1, x2, y2, scores = dets[:, 0], dets[:, 1], dets[:, 2], dets[:, 3], dets[:, 4]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        order = order[np.where(ovr <= thresh)[0] + 1]
    return keep


class Detector:
    def __init__(self, model_path: str, device: str = "auto", input_size: int = INPUT_SIZE):
        self.session = make_session(str(model_path), device)
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]
        shp = self.session.get_inputs()[0].shape
        fixed = isinstance(shp[2], int) and isinstance(shp[3], int)
        self.input_size = (int(shp[3]), int(shp[2])) if fixed else (input_size, input_size)
        self._fmc = len(self.output_names) // 3  # 3 when the model has landmarks (9 outputs)
        self._use_kps = len(self.output_names) == 9
        self._centers: dict[tuple[int, int, int], np.ndarray] = {}

    def _anchor_centers(self, h: int, w: int, stride: int) -> np.ndarray:
        key = (h, w, stride)
        c = self._centers.get(key)
        if c is None:
            c = np.stack(np.mgrid[:h, :w][::-1], axis=-1).astype(np.float32)
            c = (c * stride).reshape(-1, 2)
            c = np.repeat(c, NUM_ANCHORS, axis=0)
            self._centers[key] = c
        return c

    def detect(self, img_rgb: np.ndarray, threshold: float = 0.5, nms_thresh: float = 0.4,
               max_num: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns (boxes float32[N,4], scores float32[N], landmarks float32[N,5,2])
        in the pixel coordinates of img_rgb, highest score first."""
        in_w, in_h = self.input_size
        h, w = img_rgb.shape[:2]
        if h / w > in_h / in_w:
            new_h = in_h
            new_w = max(1, int(round(new_h * w / h)))
        else:
            new_w = in_w
            new_h = max(1, int(round(new_w * h / w)))
        scale = new_h / h
        resized = cv2.resize(img_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        canvas = np.zeros((in_h, in_w, 3), np.float32)
        canvas[:new_h, :new_w] = resized
        canvas -= 127.5
        canvas /= 128.0
        blob = canvas.transpose(2, 0, 1)[None]
        outs = self.session.run(self.output_names, {self.input_name: np.ascontiguousarray(blob)})

        fmc = self._fmc
        all_scores, all_boxes, all_kps = [], [], []
        for idx, stride in enumerate(STRIDES):
            scores = outs[idx].reshape(-1)
            bbox = outs[idx + fmc].reshape(-1, 4) * stride
            fh, fw = in_h // stride, in_w // stride
            centers = self._anchor_centers(fh, fw, stride)
            pos = np.where(scores >= threshold)[0]
            if pos.size == 0:
                continue
            c = centers[pos]
            b = bbox[pos]
            boxes = np.stack([c[:, 0] - b[:, 0], c[:, 1] - b[:, 1], c[:, 0] + b[:, 2], c[:, 1] + b[:, 3]], axis=-1)
            all_scores.append(scores[pos])
            all_boxes.append(boxes)
            if self._use_kps:
                k = outs[idx + fmc * 2].reshape(-1, 10)[pos] * stride
                k = k.reshape(-1, 5, 2) + c[:, None, :]
                all_kps.append(k)
        if not all_scores:
            return np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros((0, 5, 2), np.float32)
        scores = np.concatenate(all_scores)
        boxes = np.concatenate(all_boxes) / scale
        kps = np.concatenate(all_kps) / scale if all_kps else np.zeros((len(scores), 5, 2), np.float32)
        keep = nms(np.hstack([boxes, scores[:, None]]), nms_thresh)
        if max_num and len(keep) > max_num:
            keep = keep[:max_num]
        boxes, scores, kps = boxes[keep], scores[keep], kps[keep]
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, w)
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, h)
        return boxes.astype(np.float32), scores.astype(np.float32), kps.astype(np.float32)
