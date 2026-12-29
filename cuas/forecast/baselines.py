"""학습이 필요 없는 예측 기준선: 등속(CV) 외삽, CV 칼만, 등가속(CA).

CV 칼만(2차원): 상태 [x, y, vx, vy], 과정 잡음 q·(가속도 백색잡음), 측정 잡음 r.
q, r은 검증 세트 ADE가 최소가 되도록 격자 탐색으로 고른다(테스트는 보지 않음).
"""
from __future__ import annotations

import numpy as np

from .data import PRED


def cv_last(past: np.ndarray) -> np.ndarray:
    """마지막 한 스텝 속도로 직선 외삽. past (N,OBS,8) → (N,PRED,2)."""
    p = past[..., :2]
    v = p[:, -1] - p[:, -2]
    k = np.arange(1, PRED + 1)[None, :, None]
    return p[:, -1][:, None] + k * v[:, None]


def ca_fit(past: np.ndarray, n_fit: int = 10) -> np.ndarray:
    """최근 n_fit개 점에 2차 다항식(등가속) 적합 후 외삽(잡음 증폭에 취약 — 기준선으로만 사용)."""
    p = past[..., :2]
    t = np.arange(-n_fit + 1, 1)
    tf = np.arange(1, PRED + 1)
    A = np.stack([np.ones_like(t), t, t ** 2], 1).astype(float)
    coef = np.linalg.lstsq(A, p[:, -n_fit:].transpose(1, 0, 2).reshape(n_fit, -1), rcond=None)[0]
    Af = np.stack([np.ones_like(tf), tf, tf ** 2], 1).astype(float)
    return (Af @ coef).reshape(PRED, -1, 2).transpose(1, 0, 2)


def kalman_cv(past: np.ndarray, q: float = 0.05, r: float = 0.05, return_cov: bool = False):
    """관측열에 CV 칼만 필터를 돌린 뒤 PRED 스텝 앞까지 예측(공분산도 선택적으로 반환)."""
    p = past[..., :2]
    N = len(p)
    F_ = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], float)
    H = np.eye(2, 4)
    G = np.array([[0.5, 0], [0, 0.5], [1, 0], [0, 1]])
    Q = q * G @ G.T
    R = r * np.eye(2)
    x = np.zeros((N, 4)); x[:, :2] = p[:, 0]
    P = np.tile(np.diag([r, r, 1.0, 1.0]), (N, 1, 1))
    for t in range(1, p.shape[1]):
        x = x @ F_.T
        P = F_ @ P @ F_.T + Q
        S = H @ P @ H.T + R
        K = P @ H.T @ np.linalg.inv(S)
        x = x + np.einsum("nij,nj->ni", K, p[:, t] - x[:, :2])
        P = (np.eye(4) - K @ H) @ P
    preds, covs = [], []
    for _ in range(PRED):
        x = x @ F_.T
        P = F_ @ P @ F_.T + Q
        preds.append(x[:, :2].copy()); covs.append(P[:, :2, :2].copy())
    out = np.stack(preds, 1)
    return (out, np.stack(covs, 1)) if return_cov else out


def tune_kalman(past_val: np.ndarray, fut_val: np.ndarray) -> tuple[float, float]:
    best, arg = 1e9, (0.05, 0.05)
    for q in [0.001, 0.003, 0.01, 0.03, 0.1, 0.3]:
        for r in [0.001, 0.01, 0.05, 0.2]:
            ade = np.linalg.norm(kalman_cv(past_val, q, r) - fut_val, axis=-1).mean()
            if ade < best:
                best, arg = ade, (q, r)
    return arg
