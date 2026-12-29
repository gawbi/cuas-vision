"""로봇개(사족보행 로봇)에 감시 카메라를 달았을 때의 보행 흔들림 모델과 자이로(IMU) 시뮬레이션.

왜 '회전'만 모델링하나?
  표적은 수백 m 밖에 있으므로 몸통의 상하 병진(수 cm)은 화면에서 0.01px 수준이라 무시할 수 있고,
  영상 운동은 카메라 '회전'이 만든다 → 순수 회전 호모그래피  H = K · Rᵀ · K⁻¹  (기준 화면 → 흔들린 화면).

트롯(trot) 보행 모델(가정 — 논문 표에 명시, 진폭은 0~2°로 훑어서 민감도를 본다)
  - 대각선 다리 쌍이 번갈아 디딘다 → 상하·피치 진동은 '걸음마다'(보행 주파수 f의 2배),
    롤·요 진동은 좌우가 한 번씩 바뀌는 '보행 주기마다'(f).
  - 수준 L(도): 피치 진폭 L(+2차 조화파 0.3L), 롤 0.6L, 요 0.4L, 고주파 진동 σ = 0.1L(8Hz 저역통과 잡음).
  - f ~ U(1.6, 2.4) Hz.
모션 블러: 노출 10ms 동안의 회전을 하위 시점 n_sub개로 나눠 평균(회전 블러를 정확히 재현).
자이로: 실제 각속도 + 백색잡음 + 클립마다 고정된 잔여 바이어스 + 카메라와의 시각 동기 오차.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

HFOV_DEG = 24.0  # 열화상 카메라 수평 화각(가시광 카메라도 비슷한 화각으로 맞춰 촬영) — 데이터셋 논문 기준 가정값


@dataclass(frozen=True)
class GaitConfig:
    stride_hz: tuple = (1.6, 2.4)   # 보행 주파수 범위
    roll_ratio: float = 0.6
    yaw_ratio: float = 0.4
    jitter_ratio: float = 0.1
    jitter_cut_hz: float = 8.0
    exposure_s: float = 0.010
    n_sub: int = 4
    gyro_rate_hz: float = 200.0
    gyro_noise_dps: float = 0.2     # 샘플당 백색잡음 σ [°/s] (200Hz)
    gyro_bias_dps: float = 0.05     # 시작 시 정지 보정 후 남는 바이어스 σ [°/s] — 클립마다 고정
    gyro_bias_poor_dps: float = 0.5  # 보정하지 않은 저가 IMU(민감도 비교용)
    sync_ms: float = 3.0            # IMU–카메라 시각 동기 오차(±, 균등분포)
    fusion_tau_s: float = 3.0       # 상보 필터 시간상수: 이보다 느린 운동은 영상, 빠른 운동은 IMU를 믿는다


def camera_K(width: int, height: int, hfov_deg: float = HFOV_DEG) -> np.ndarray:
    """핀홀 카메라 내부 행렬(주점 = 화면 중심)."""
    f = (width / 2) / np.tan(np.deg2rad(hfov_deg) / 2)
    return np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]], np.float64)


def rotation(pitch: float, yaw: float, roll: float) -> np.ndarray:
    """카메라 회전 R = Rz(roll)·Ry(yaw)·Rx(pitch) — 라디안."""
    cx, sx = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    cz, sz = np.cos(roll), np.sin(roll)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def homography(angles: np.ndarray, K: np.ndarray) -> np.ndarray:
    """기준 화면 좌표 → 카메라가 angles(피치, 요, 롤)만큼 돌았을 때의 화면 좌표."""
    return K @ rotation(*angles).T @ np.linalg.inv(K)


def warp_points(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    p = np.c_[pts, np.ones(len(pts))] @ H.T
    return p[:, :2] / p[:, 2:3]


def warp_boxes(H: np.ndarray, xywh: np.ndarray, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    """박스 네 모서리를 옮긴 뒤 축정렬 외접 박스로(영상 안으로 자름). 화면 밖으로 나간 박스는 keep=False."""
    xywh = np.asarray(xywh, np.float64).reshape(-1, 4)
    if len(xywh) == 0:
        return np.zeros((0, 4), np.float32), np.zeros(0, bool)
    x, y, bw, bh = xywh.T
    corners = np.stack([np.c_[x, y], np.c_[x + bw, y], np.c_[x, y + bh], np.c_[x + bw, y + bh]], 1)
    wc = warp_points(H, corners.reshape(-1, 2)).reshape(-1, 4, 2)
    x0, y0 = np.clip(wc[..., 0].min(1), 0, w), np.clip(wc[..., 1].min(1), 0, h)
    x1, y1 = np.clip(wc[..., 0].max(1), 0, w), np.clip(wc[..., 1].max(1), 0, h)
    keep = (x1 - x0 >= 1) & (y1 - y0 >= 1)
    return np.stack([x0, y0, x1 - x0, y1 - y0], 1).astype(np.float32), keep


def translation(dx: float, dy: float) -> np.ndarray:
    return np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1]], np.float64)


class GaitShake:
    """클립 하나의 보행 흔들림 — 연속 시간 t(초)의 카메라 자세각(피치, 요, 롤)."""

    def __init__(self, level_deg: float, duration_s: float, rng: np.random.Generator, cfg: GaitConfig = GaitConfig()):
        self.cfg, self.level = cfg, float(level_deg)
        self.f = float(rng.uniform(*cfg.stride_hz))
        self.ph = rng.uniform(0, 2 * np.pi, 4)
        A = np.deg2rad(level_deg)
        self.amp = np.array([A, cfg.yaw_ratio * A, cfg.roll_ratio * A])
        # 고주파 진동: 1kHz 격자의 백색잡음을 1차 저역통과(차단 8Hz) 후 표준편차를 jitter_ratio·A로 맞춤
        self.dt, self.t0 = 1e-3, -0.5
        n = int((duration_s + 1.0) / self.dt) + 1
        w = rng.normal(size=(n, 3))
        a = 1 - np.exp(-2 * np.pi * cfg.jitter_cut_hz * self.dt)
        j = np.zeros_like(w)
        for i in range(1, n):
            j[i] = j[i - 1] + a * (w[i] - j[i - 1])
        j /= j[n // 10:].std(0) + 1e-12
        self.jit = j * (cfg.jitter_ratio * A)

    def angles(self, t) -> np.ndarray:
        t = np.atleast_1d(np.asarray(t, np.float64))
        w1, w2 = 2 * np.pi * self.f, 4 * np.pi * self.f
        pitch = self.amp[0] * (np.sin(w2 * t + self.ph[0]) + 0.3 * np.sin(2 * w2 * t + self.ph[1]))
        yaw = self.amp[1] * np.sin(w1 * t + self.ph[2])
        roll = self.amp[2] * np.sin(w1 * t + self.ph[3])
        idx = np.clip(np.round((t - self.t0) / self.dt).astype(int), 0, len(self.jit) - 1)
        return np.stack([pitch, yaw, roll], 1) + self.jit[idx]

    def H(self, t: float, K: np.ndarray) -> np.ndarray:
        return homography(self.angles(t)[0], K)

    def render(self, img: np.ndarray, t: float, K: np.ndarray) -> np.ndarray:
        """노출 시간 동안의 회전을 평균한 흔들린 프레임(모션 블러 포함)."""
        if self.level == 0:
            return img
        c = self.cfg
        h, w = img.shape[:2]
        ts = t - c.exposure_s / 2 + (np.arange(c.n_sub) + 0.5) / c.n_sub * c.exposure_s
        acc = np.zeros(img.shape, np.float32)
        for a in self.angles(ts):
            acc += cv2.warpPerspective(img, homography(a, K), (w, h), flags=cv2.INTER_LINEAR,
                                       borderMode=cv2.BORDER_REPLICATE)
        return np.clip(acc / c.n_sub + 0.5, 0, 255).astype(np.uint8)


class Gyro:
    """카메라와 강체로 붙은 자이로의 측정을 적분한 자세각 추정."""

    def __init__(self, shake: GaitShake, duration_s: float, rng: np.random.Generator, bias_dps: float | None = None):
        c = shake.cfg
        dt = 1.0 / c.gyro_rate_hz
        self.t = np.arange(-0.2, duration_s + 0.2, dt)
        delay = rng.uniform(-c.sync_ms, c.sync_ms) / 1e3
        ang = shake.angles(self.t + delay)            # 동기 오차만큼 어긋난 시각의 자세
        rate = np.gradient(ang, dt, axis=0)           # 작은 각에서 오일러각 미분 ≈ 몸체 각속도
        rate = rate + rng.normal(0, np.deg2rad(c.gyro_bias_dps if bias_dps is None else bias_dps), 3)
        rate = rate + rng.normal(0, np.deg2rad(c.gyro_noise_dps), rate.shape)
        est = np.concatenate([[ang[0]], ang[0] + np.cumsum((rate[1:] + rate[:-1]) / 2 * dt, 0)])
        self.est = est

    def angles(self, t) -> np.ndarray:
        t = np.atleast_1d(np.asarray(t, np.float64))
        return np.stack([np.interp(t, self.t, self.est[:, k]) for k in range(3)], 1)
