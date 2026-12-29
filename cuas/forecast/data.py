"""궤적 예측용 데이터 창(window) 만들기.

- 10Hz GT 궤적에서 과거 1초(10스텝) 관측 → 미래 1초(10스텝) 위치를 맞힌다.
- 좌표: 카메라 운동을 뺀 화면 좌표, 단위는 '영상 너비의 %'(열화상 1% = 3.2px, 가시광 1% = 6.4px).
- 마지막 관측 위치를 원점으로 옮긴 상대 좌표를 쓴다(이동 불변성).
- 2스텝 이하 결측은 선형 보간, 그보다 길면 그 창은 버린다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..common import CLASS_TO_ID, SENSOR_SIZE
from ..data.gt_tracks import load_gt_track

OBS, PRED, WIN_STRIDE = 10, 10, 5
IN_DIM = 8  # 상대 위치 2 + 속도 2 + log 크기 2 + 센서 2


def clip_centers(cid: str, sensor: str, compensate: bool = True):
    t = load_gt_track(cid)
    b, p = t["boxes"].astype(np.float64), t["present"]
    W = SENSOR_SIZE[sensor][0]
    c = np.stack([b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1)
    if compensate:
        c = c - t["ego_cum"]
    size = np.log(np.maximum(b[:, 2:4], 1.0) * 100.0 / W)
    return c * 100.0 / W, size, p, t["frames"]


def _fill_small_gaps(x: np.ndarray, p: np.ndarray, max_gap: int = 2) -> tuple[np.ndarray, np.ndarray]:
    x, ok = x.copy(), p.copy()
    idx = np.where(p)[0]
    if len(idx) < 2:
        return x, ok
    for a, b in zip(idx[:-1], idx[1:]):
        if 1 < b - a <= max_gap + 1:
            for k in range(a + 1, b):
                w = (k - a) / (b - a)
                x[k] = (1 - w) * x[a] + w * x[b]
                ok[k] = True
    return x, ok


def make_windows(m: pd.DataFrame, clips: list[str], compensate: bool = True) -> dict:
    meta = m.set_index("clip_id")
    P, F, S, Y, C, MV, CL, T0 = [], [], [], [], [], [], [], []
    for cid in clips:
        sensor = meta.at[cid, "sensor"]
        c, size, p, frames = clip_centers(cid, sensor, compensate)
        c, ok = _fill_small_gaps(c, p)
        size, _ = _fill_small_gaps(size, p)
        L = OBS + PRED
        for s in range(0, len(c) - L + 1, WIN_STRIDE):
            if not ok[s:s + L].all():
                continue
            seg, sz = c[s:s + L], size[s:s + L]
            origin = seg[OBS - 1]
            rel = seg - origin
            vel = np.diff(seg, axis=0, prepend=seg[:1])
            sens = np.array([1, 0] if sensor == "IR" else [0, 1], np.float32)
            past = np.concatenate([rel[:OBS], vel[:OBS], sz[:OBS], np.tile(sens, (OBS, 1))], 1)
            P.append(past.astype(np.float32)); F.append(rel[OBS:].astype(np.float32))
            S.append(sensor); Y.append(CLASS_TO_ID[meta.at[cid, "cls"]]); C.append(cid)
            MV.append(int(meta.at[cid, "camera_moving"])); T0.append(int(frames[s + OBS - 1]))
    return {"past": np.stack(P) if P else np.zeros((0, OBS, IN_DIM), np.float32),
            "future": np.stack(F) if F else np.zeros((0, PRED, 2), np.float32),
            "sensor": np.array(S), "cls": np.array(Y), "clip": np.array(C), "moving": np.array(MV), "t0": np.array(T0)}
