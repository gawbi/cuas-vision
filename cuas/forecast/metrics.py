"""궤적 예측 평가 지표.

- ADE/FDE: 평균/최종 변위 오차. K=1은 '대표 예측'(표본 평균), minK는 K개 표본 중 최선(best-of-K).
  best-of-K만 보면 표본을 넓게 뿌리기만 해도 좋아 보이므로 아래 '정직한' 지표를 함께 본다.
- 에너지 점수(Energy Score, 적정 채점규칙): ES = E‖Y − y‖ − ½ E‖Y − Y′‖  (작을수록 좋음)
- NLL: 최종 시점 표본의 가우시안 KDE로 GT의 음의 로그우도
- 90% 포함률: GT 최종 위치가 '표본의 90%가 들어가는 원' 안에 드는 비율(잘 보정되면 ≈0.9)
"""
from __future__ import annotations

import numpy as np


def ade_fde(pred: np.ndarray, gt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """pred (N,PRED,2), gt (N,PRED,2) → 창별 ADE, FDE."""
    d = np.linalg.norm(pred - gt, axis=-1)
    return d.mean(1), d[:, -1]


def sample_metrics(samples: np.ndarray, gt: np.ndarray) -> dict:
    """samples (N,K,PRED,2)."""
    N, K = samples.shape[:2]
    mean = samples.mean(1)
    ade1, fde1 = ade_fde(mean, gt)
    d = np.linalg.norm(samples - gt[:, None], axis=-1)            # (N,K,PRED)
    min_ade, min_fde = d.mean(2).min(1), d[:, :, -1].min(1)
    flat, gflat = samples.reshape(N, K, -1), gt.reshape(N, -1)
    term1 = np.linalg.norm(flat - gflat[:, None], axis=-1).mean(1)
    pair = np.linalg.norm(flat[:, :, None] - flat[:, None], axis=-1)
    es = term1 - 0.5 * pair.sum((1, 2)) / max(K * (K - 1), 1)
    last = samples[:, :, -1]                                         # (N,K,2)
    mu = last.mean(1)
    r = np.linalg.norm(last - mu[:, None], axis=-1)
    r90 = np.quantile(r, 0.9, axis=1)
    cover = np.linalg.norm(gt[:, -1] - mu, axis=-1) <= np.maximum(r90, 1e-6)
    # KDE NLL (Scott 대역폭, 2차원 등방)
    bw = np.maximum(last.std(1).mean(1) * K ** (-1 / 6), 0.05)
    diff2 = ((last - gt[:, -1][:, None]) ** 2).sum(-1)
    dens = np.exp(-diff2 / (2 * bw[:, None] ** 2)).mean(1) / (2 * np.pi * bw ** 2)
    nll = -np.log(np.maximum(dens, 1e-12))
    return {"ade": ade1, "fde": fde1, "min_ade": min_ade, "min_fde": min_fde, "es": es, "cover90": cover.astype(float),
            "nll": nll, "miss2": (fde1 > 2.0).astype(float)}


def summarize(per: dict, mask: np.ndarray | None = None) -> dict:
    out = {}
    for k, v in per.items():
        v = v if mask is None else v[mask]
        out[k] = float(np.mean(v)) if len(v) else None
    out["n"] = int(len(next(iter(per.values()))) if mask is None else mask.sum())
    return out
