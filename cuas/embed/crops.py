"""표적 크롭과 밝기 통계 추출.

- 크롭: 박스 중심에서 한 변 = max(w, h) × CONTEXT 인 정사각 영역을 32×32로 리샘플(주변 맥락 포함)
- 밝기 통계(원해상도): 박스 안 평균·표준편차·최대, 주변 고리(박스 2배 영역 − 박스) 평균, 대비
  → 열화상에서 새의 날갯짓은 표적 밝기·크기의 주기적 깜빡임으로 나타난다(시계열 특징으로 사용).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

CROP = 32
CONTEXT = 2.0
N_STATS = 6


def _crop(gray3: np.ndarray, box: np.ndarray) -> np.ndarray:
    H, W = gray3.shape[:2]
    cx, cy = box[0] + box[2] / 2, box[1] + box[3] / 2
    side = max(box[2], box[3], 6.0) * CONTEXT
    M = np.float32([[CROP / side, 0, CROP / 2 - cx * CROP / side], [0, CROP / side, CROP / 2 - cy * CROP / side]])
    interp = cv2.INTER_AREA if side > CROP else cv2.INTER_LINEAR
    return cv2.warpAffine(gray3, M, (CROP, CROP), flags=interp, borderMode=cv2.BORDER_REPLICATE)


def _stats(gray: np.ndarray, box: np.ndarray) -> np.ndarray:
    H, W = gray.shape
    x0, y0 = int(max(0, np.floor(box[0]))), int(max(0, np.floor(box[1])))
    x1, y1 = int(min(W, np.ceil(box[0] + box[2]))), int(min(H, np.ceil(box[1] + box[3])))
    if x1 <= x0 or y1 <= y0:
        return np.zeros(N_STATS, np.float32)
    inner = gray[y0:y1, x0:x1].astype(np.float32) / 255.0
    bw, bh = x1 - x0, y1 - y0
    X0, Y0 = max(0, x0 - bw // 2), max(0, y0 - bh // 2)
    X1, Y1 = min(W, x1 + bw // 2), min(H, y1 + bh // 2)
    outer = gray[Y0:Y1, X0:X1].astype(np.float32) / 255.0
    ring_sum = outer.sum() - inner.sum()
    ring_n = max(outer.size - inner.size, 1)
    ring_mean = ring_sum / ring_n
    return np.array([inner.mean(), inner.std(), inner.max(), ring_mean, inner.mean() - ring_mean,
                     np.abs(inner - ring_mean).max()], np.float32)


def crops_for_frames(video_path: Path, frame_boxes: dict[int, list[np.ndarray]]) -> dict[int, list[tuple]]:
    """{프레임: [박스,...]} 요청에 대해 영상을 한 번만 순차로 읽어 (crop, stats) 목록을 돌려준다."""
    want = sorted(frame_boxes)
    out: dict[int, list[tuple]] = {}
    if not want:
        return out
    cap = cv2.VideoCapture(str(video_path))
    t, k = 0, 0
    while k < len(want) and cap.grab():
        if t == want[k]:
            ok, img = cap.retrieve()
            if ok:
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                src = img if img.ndim == 3 else cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
                out[t] = [(_crop(src, np.asarray(b, np.float32)), _stats(gray, np.asarray(b, np.float32)))
                          for b in frame_boxes[t]]
            k += 1
        t += 1
    cap.release()
    return out
