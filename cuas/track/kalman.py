"""등속(Constant Velocity) 칼만 필터 — 박스 상태 [cx, cy, w, h, vx, vy, vw, vh].

예측:  x_{t|t-1} = F x_{t-1},          P_{t|t-1} = F P F^T + Q
갱신:  K = P H^T (H P H^T + R)^{-1},   x_t = x_{t|t-1} + K (z_t - H x_{t|t-1}),   P_t = (I - K H) P_{t|t-1}
- 잡음 크기는 박스 크기에 비례(작은 표적은 작은 잡음) — ByteTrack/BoT-SORT 방식.
- 카메라 운동 보정: 예측 전에 화면 이동량(dx, dy)만큼 위치를 옮긴다(BoT-SORT의 CMC와 같은 역할).
"""
from __future__ import annotations

import numpy as np

STD_POS = 1.0 / 20   # 위치 잡음: 박스 크기 대비 비율
STD_VEL = 1.0 / 160  # 속도 잡음


class KalmanBox:
    def __init__(self, xywh: np.ndarray, dt: float = 1.0):
        cx, cy = xywh[0] + xywh[2] / 2, xywh[1] + xywh[3] / 2
        self.x = np.array([cx, cy, xywh[2], xywh[3], 0, 0, 0, 0], np.float64)
        s = max(xywh[2], xywh[3], 4.0)
        self.P = np.diag(np.square([2 * STD_POS * s] * 4 + [10 * STD_VEL * s] * 4))
        self.F = np.eye(8)
        self.F[:4, 4:] = dt * np.eye(4)
        self.H = np.eye(4, 8)

    def _scale(self) -> float:
        return max(self.x[2], self.x[3], 4.0)

    def predict(self, ego_shift: tuple[float, float] = (0.0, 0.0)) -> np.ndarray:
        self.x[0] += ego_shift[0]
        self.x[1] += ego_shift[1]
        s = self._scale()
        Q = np.diag(np.square([STD_POS * s] * 4 + [STD_VEL * s] * 4))
        self.x = self.F @ self.x
        self.x[2:4] = np.maximum(self.x[2:4], 1.0)
        self.P = self.F @ self.P @ self.F.T + Q
        return self.box()

    def update(self, xywh: np.ndarray) -> None:
        z = np.array([xywh[0] + xywh[2] / 2, xywh[1] + xywh[3] / 2, xywh[2], xywh[3]])
        s = self._scale()
        R = np.diag(np.square([STD_POS * s] * 4))
        S = self.H @ self.P @ self.H.T + R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (z - self.H @ self.x)
        self.P = (np.eye(8) - K @ self.H) @ self.P

    def box(self) -> np.ndarray:
        cx, cy, w, h = self.x[:4]
        return np.array([cx - w / 2, cy - h / 2, w, h], np.float32)

    def velocity(self) -> np.ndarray:
        return self.x[4:6].copy()
