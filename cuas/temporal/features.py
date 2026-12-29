"""궤적 → 토큰 특징 (Track Transformer 입력).

한 시점(0.1초) 토큰 = [외형 임베딩 128 | 운동학 10 | 밝기 통계 6 | 센서 2]
운동학은 '카메라 운동을 뺀' 좌표에서 계산하고, 화면 절대 위치는 넣지 않는다.
  (카메라가 표적을 따라가면 표적이 화면 중앙에 고정 → 절대 위치·화면 속도만으로 항공기/헬기를 맞히는 지름길)
단위: 위치·속도는 '영상 너비의 %' — 열화상(320px)과 가시광(640px)의 화각이 비슷해서 서로 비교 가능.
"""
from __future__ import annotations

import numpy as np

KIN_NAMES = ["vx", "vy", "ax", "ay", "vx_rel", "vy_rel", "log_w", "log_h", "log_aspect", "dlog_area"]
STAT_NAMES = ["in_mean", "in_std", "in_max", "ring_mean", "contrast", "max_dev"]
EMB_DIM = 128
FEAT_DIM = EMB_DIM + len(KIN_NAMES) + len(STAT_NAMES) + 2


def kinematics(boxes: np.ndarray, present: np.ndarray, ego_cum: np.ndarray, img_w: int,
               compensate: bool = True) -> np.ndarray:
    """boxes(T,4) → 운동학 특징(T,10). 결측 시점은 앞뒤 값으로 선형 보간 후 계산(마스크는 따로 유지)."""
    T = len(boxes)
    b = boxes.astype(np.float64).copy()
    if present.sum() == 0:
        return np.zeros((T, len(KIN_NAMES)), np.float32)
    idx = np.where(present)[0]
    for k in range(4):  # 결측 보간(끝은 가장 가까운 값으로)
        b[:, k] = np.interp(np.arange(T), idx, b[idx, k])
    cx, cy = b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2
    if compensate:
        cx, cy = cx - ego_cum[:, 0], cy - ego_cum[:, 1]
    scale = 100.0 / img_w
    px, py = cx * scale, cy * scale
    vx, vy = np.diff(px, prepend=px[0]), np.diff(py, prepend=py[0])
    ax, ay = np.diff(vx, prepend=vx[0]), np.diff(vy, prepend=vy[0])
    size = np.maximum(np.maximum(b[:, 2], b[:, 3]), 1.0) * scale
    w, h = np.maximum(b[:, 2], 1.0) * scale, np.maximum(b[:, 3], 1.0) * scale
    log_area = np.log(w * h)
    feats = np.stack([vx, vy, ax, ay, vx / size, vy / size, np.log(w), np.log(h), np.log(w / h),
                      np.diff(log_area, prepend=log_area[0])], 1)
    return np.nan_to_num(feats).astype(np.float32)


def build_tokens(emb: np.ndarray, boxes: np.ndarray, present: np.ndarray, stats: np.ndarray, ego_cum: np.ndarray,
                 sensor: str, img_w: int, compensate: bool = True) -> np.ndarray:
    kin = kinematics(boxes, present, ego_cum, img_w, compensate)
    sens = np.tile(np.array([1, 0] if sensor == "IR" else [0, 1], np.float32), (len(boxes), 1))
    return np.concatenate([emb.astype(np.float32), kin, stats.astype(np.float32), sens], 1)


# 특징 묶음(절제 실험용): 토큰 차원에서 어느 열을 쓸지
def feature_mask(kind: str) -> np.ndarray:
    m = np.zeros(FEAT_DIM, bool)
    e0, k0 = 0, EMB_DIM
    s0, z0 = k0 + len(KIN_NAMES), k0 + len(KIN_NAMES) + len(STAT_NAMES)
    if kind in ("all", "appearance"):
        m[e0:k0] = True
    if kind == "all":
        m[k0:s0] = True
    if kind == "motion":     # 순수 동역학(속도·가속도·상대속도·면적 변화) — 절대 크기는 뺀다
        m[k0:k0 + 6] = True
        m[k0 + 9] = True
    if kind in ("all", "appearance", "stats"):
        m[s0:z0] = True
    if kind == "size":       # 크기만(지름길 점검): log_w, log_h, log_aspect
        m[k0 + 6:k0 + 9] = True
    m[z0:] = True            # 센서 표시는 항상 포함
    return m
