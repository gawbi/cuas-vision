"""카메라 자체 운동(ego-motion) 추정.

[왜 필요한가] 이 데이터셋은 카메라가 팬·틸트 플랫폼 위에 있어, 항공기·헬기 클립의 절반가량에서
카메라가 표적을 따라 움직인다. 영상 좌표의 표적 움직임 = (표적 실제 움직임) − (카메라 움직임) 이므로,
보정하지 않으면 모델이 "표적이 화면에서 안 움직이면 항공기" 같은 지름길을 배운다.

[방법] 연속 프레임 사이의 전역 평행이동을 위상상관(phase correlation)으로 추정한다.
  - 두 영상의 푸리에 변환 F1, F2에서 교차 파워 스펙트럼 R = F1·conj(F2)/|F1·conj(F2)| 의 역변환은
    평행이동 (dx, dy) 위치에 델타 피크를 가진다. 피크 높이(response)가 추정 신뢰도.
  - 표적 박스 영역은 배경 중앙값으로 덮어 표적 자체의 움직임이 섞이지 않게 한다.
  - 작은 팬·틸트 각에서는 회전이 화면상 평행이동으로 근사된다(핀홀 모델, 초점거리 f에서 Δx ≈ f·Δθ).
"""
from __future__ import annotations

import cv2
import numpy as np

WORK_SIZE = (320, 256)  # 가시광(640×512)도 이 크기로 줄여 계산 → 이동량은 다시 원래 배율로 환산


def _mask_targets(gray: np.ndarray, boxes: list, scale: float, pad: float = 4.0) -> np.ndarray:
    if not boxes:
        return gray
    g = gray.copy()
    med = float(np.median(g))
    h, w = g.shape
    for b in boxes:
        x0 = int(max(0, b[0] * scale - pad)); y0 = int(max(0, b[1] * scale - pad))
        x1 = int(min(w, (b[0] + b[2]) * scale + pad)); y1 = int(min(h, (b[1] + b[3]) * scale + pad))
        g[y0:y1, x0:x1] = med
    return g


def estimate_clip_egomotion(video_path: str, frames_boxes: list, src_size: tuple[int, int]) -> dict:
    """클립 전체의 프레임 간 카메라 이동량(원본 픽셀 단위)과 신뢰도를 계산.

    반환: shifts (T,2) — 프레임 t-1 → t 의 화면 이동(dx, dy), response (T,), texture (T,)
          cum (T,2) — 누적 카메라 이동(첫 프레임 기준). 보정 좌표 = 영상 좌표 − cum
    """
    scale = WORK_SIZE[0] / src_size[0]
    cap = cv2.VideoCapture(str(video_path))
    win = cv2.createHanningWindow(WORK_SIZE, cv2.CV_32F)
    shifts, resp, tex = [[0.0, 0.0]], [1.0], []
    prev = None
    t = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        if gray.shape[1] != WORK_SIZE[0]:
            gray = cv2.resize(gray, WORK_SIZE, interpolation=cv2.INTER_AREA)
        boxes = [o[:4] for o in frames_boxes[t]] if t < len(frames_boxes) else []
        g = _mask_targets(gray.astype(np.float32), boxes, scale)
        # 질감(texture): 구름·지평선 등 배경 구조가 있어야 이동 추정이 믿을 만하다
        tex.append(float(np.mean(np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0))) + np.mean(np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1)))))
        if prev is not None:
            (dx, dy), r = cv2.phaseCorrelate(prev, g, win)
            shifts.append([dx / scale, dy / scale])
            resp.append(float(r))
        prev = g
        t += 1
    cap.release()
    shifts = np.asarray(shifts[: max(1, t)], dtype=np.float32)
    resp = np.asarray(resp[: max(1, t)], dtype=np.float32)
    tex = np.asarray(tex, dtype=np.float32) if tex else np.zeros(1, np.float32)
    # 신뢰도가 낮은 프레임(평평한 하늘 등)은 이동 0으로 둔다(과보정 방지) — 비율은 감사표에 기록
    unreliable = resp < 0.05
    shifts_c = shifts.copy()
    shifts_c[unreliable] = 0.0
    cum = np.cumsum(shifts_c, axis=0)
    mag = np.hypot(shifts[:, 0], shifts[:, 1])
    return {
        "n_frames": int(t),
        "shifts": shifts_c,
        "response": resp,
        "texture": tex,
        "cum": cum,
        "summary": {
            "ego_median_px": float(np.median(mag)),
            "ego_p90_px": float(np.percentile(mag, 90)),
            "ego_moving_frac": float(np.mean(mag > 0.5)),     # 프레임당 0.5px 넘게 움직인 비율
            "ego_unreliable_frac": float(np.mean(unreliable)),
            "ego_total_px": float(np.hypot(*cum[-1])) if len(cum) else 0.0,
            "texture_mean": float(np.mean(tex)),
        },
    }
