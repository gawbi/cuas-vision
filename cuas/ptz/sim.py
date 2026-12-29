"""가상 PTZ 짐벌 시뮬레이션 — 예측으로 지연을 보상하면 표적을 화면 안에 더 잘 붙잡는가?

(감시 카메라의 '센서 지향' 문제. 무기 조준과는 무관하다.)
- 고정 카메라 클립의 전체 화면을 '광각 감시 카메라', 그 안의 좁은 창(화면 폭의 20%, 5배 줌)을 'PTZ 카메라'로 본다.
- 관측 지연 L(0·100·200·400ms): 시각 t의 조준점은 t−L까지의 관측만으로 정해야 한다.
- 짐벌 동역학: g_{t+1} = g_t + clip(k·(a_t − g_t), ±v_max)  (1차 지연 + 회전 속도 제한)
- 조준점 a_t: (1) 마지막 관측(보정 없음) (2) 칼만 CV 예측 (3) 학습 결정론 예측 (4) 흐름정합 1-스텝 표본 평균
- 지표: 표적이 줌 창 안에 있는 시간 비율, 중심 오차 RMS(영상 폭 %)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from ..common import SENSOR_SIZE
from ..forecast.baselines import kalman_cv
from ..forecast.data import OBS, PRED, _fill_small_gaps, clip_centers
from ..forecast.models import FORECASTERS
from ..forecast.train import _scale_past

ZOOM_W = 20.0          # 줌 창 너비(영상 폭의 %)
GAIN, VMAX = 0.6, 3.0  # 짐벌 추종 이득, 최대 이동(%/0.1초 = 초당 30%)


def windows_from_obs(c: np.ndarray, size: np.ndarray, sensor: str, ends: np.ndarray) -> np.ndarray:
    """관측 끝 시점들 ends에 대해 예측 모델 입력(과거 10스텝 창)을 만든다."""
    sens = np.array([1, 0] if sensor == "IR" else [0, 1], np.float32)
    out = []
    for e in ends:
        seg, sz = c[e - OBS + 1:e + 1], size[e - OBS + 1:e + 1]
        rel = seg - seg[-1]
        vel = np.diff(seg, axis=0, prepend=seg[:1])
        out.append(np.concatenate([rel, vel, sz, np.tile(sens, (OBS, 1))], 1))
    return np.stack(out).astype(np.float32)


def simulate(truth: np.ndarray, aims: np.ndarray, aspect: float) -> dict:
    g = truth[0].copy()
    half = np.array([ZOOM_W / 2, ZOOM_W * aspect / 2])
    err, inside = [], []
    for t in range(len(truth)):
        step = np.clip(GAIN * (aims[t] - g), -VMAX, VMAX)
        g = g + step
        d = truth[t] - g
        err.append(np.hypot(*d)); inside.append(bool((np.abs(d) <= half).all()))
    return {"rms": float(np.sqrt(np.mean(np.square(err)))), "in_view": float(np.mean(inside))}


def run_gimbal(m: pd.DataFrame, fold: int, fc_dir, latencies=(0, 1, 2, 4), qr=(0.03, 0.05), device="cpu") -> dict:
    import json

    meta = json.loads((fc_dir / f"fold{fold}" / "metrics.json").read_text(encoding="utf-8"))
    s = meta["scale"]
    qr = tuple(meta.get("kalman_qr", qr))
    learned = {}
    for name in ("det", "flow"):
        p = fc_dir / f"{name}_fold{fold}.pt"
        if p.exists():
            net = FORECASTERS[name]().to(device)
            net.load_state_dict(torch.load(p, map_location=device))
            learned[name] = net.eval()
    clips = m[(m.fold == fold) & (m.camera_moving == 0)]
    res = {L: {k: [] for k in ["last", "kalman", *learned]} for L in latencies}
    for r in clips.itertuples():
        c, size, p, _ = clip_centers(r.clip_id, r.sensor, compensate=True)
        c, ok = _fill_small_gaps(c, p)
        size, _ = _fill_small_gaps(size, p)
        if not ok.all():   # 긴 결측이 있는 클립은 제외(단순화)
            continue
        aspect = SENSOR_SIZE[r.sensor][1] / SENSOR_SIZE[r.sensor][0]
        for L in latencies:
            t_idx = np.arange(OBS - 1 + L, len(c))
            ends = t_idx - L
            truth = c[t_idx]
            if len(t_idx) < 10:
                continue
            past = windows_from_obs(c, size, r.sensor, ends)
            last = c[ends]
            aims = {"last": last}
            if L > 0:
                aims["kalman"] = last + kalman_cv(past, *qr)[:, L - 1]
                with torch.no_grad():
                    X = torch.from_numpy(_scale_past(past, s)).to(device)
                    for name, net in learned.items():
                        smp = net.sample(X, 1 if name == "det" else 20, **({"steps": 1} if name == "flow" else {}))
                        aims[name] = last + smp.mean(1)[:, L - 1].cpu().numpy() * s
            else:
                for k in ["kalman", *learned]:
                    aims[k] = last
            for k, a in aims.items():
                res[L][k].append(simulate(truth, a, aspect))
    out = {}
    for L, d in res.items():
        out[f"latency_{L * 100}ms"] = {k: {"in_view": float(np.mean([x["in_view"] for x in v])) if v else None,
                                           "rms": float(np.mean([x["rms"] for x in v])) if v else None,
                                           "n_clips": len(v)} for k, v in d.items()}
    return out
