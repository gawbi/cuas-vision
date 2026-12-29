"""다중 표적 추적기 (수업 9주: 유사도 학습 & 객체 추적).

ByteTrack식 2단계 연관 + 작은 표적용 '완충 IoU'(Buffered IoU) + 선택적 외형 유사도.
1) 모든 트랙을 칼만으로 예측(카메라 운동 보정 포함)
2) 높은 신뢰도 검출 ↔ 트랙: 비용 = (1-λ)(1-BIoU) + λ(1-cos)/2 를 헝가리안으로 최소화
3) 남은 트랙 ↔ 낮은 신뢰도 검출: BIoU만으로 한 번 더 연관(가려짐·흐림으로 점수가 떨어진 표적 구제)
4) 짝 없는 높은 신뢰도 검출은 새 트랙, 오래 갱신 안 된 트랙은 종료
[완충 IoU] 10~20px 표적이 0.1초에 자기 크기만큼 움직이면 일반 IoU가 0이 되어 연관이 끊긴다.
          두 박스를 크기의 b배만큼 넓혀 IoU를 계산하면 겹침 공간이 생긴다(C-BIoU, Yang et al. 2023).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..det.evaluate import iou_matrix
from .kalman import KalmanBox


def buffered(xywh: np.ndarray, b: float) -> np.ndarray:
    if len(xywh) == 0:
        return xywh
    out = xywh.astype(np.float32).copy()
    out[:, 0] -= b * xywh[:, 2]
    out[:, 1] -= b * xywh[:, 3]
    out[:, 2] *= 1 + 2 * b
    out[:, 3] *= 1 + 2 * b
    return out


@dataclass
class Track:
    tid: int
    kf: KalmanBox
    hits: int = 1
    miss: int = 0
    frames: list = field(default_factory=list)
    boxes: list = field(default_factory=list)
    conf: list = field(default_factory=list)
    scores: list = field(default_factory=list)
    matched: list = field(default_factory=list)
    emb: np.ndarray | None = None

    def record(self, frame: int, box, conf: float, scores, matched: bool):
        self.frames.append(frame)
        self.boxes.append(np.asarray(box, np.float32))
        self.conf.append(float(conf))
        self.scores.append(np.asarray(scores, np.float32))
        self.matched.append(bool(matched))

    def as_dict(self) -> dict:
        # 끝부분의 '예측만 하고 못 찾은' 구간은 잘라낸다
        last = max(i for i, m in enumerate(self.matched) if m)
        sl = slice(0, last + 1)
        return {"tid": self.tid, "frames": np.array(self.frames[sl], np.int32), "boxes": np.stack(self.boxes[sl]),
                "conf": np.array(self.conf[sl], np.float32), "scores": np.stack(self.scores[sl]),
                "matched": np.array(self.matched[sl], bool), "hits": self.hits}


class Tracker:
    def __init__(self, high: float = 0.35, low: float = 0.08, new: float = 0.45, max_miss: int = 15,
                 buffer: float = 0.5, match_thr: float = 0.9, appear_w: float = 0.0, min_hits: int = 3, nc: int = 4):
        self.high, self.low, self.new, self.max_miss = high, low, new, max_miss
        self.buffer, self.match_thr, self.appear_w, self.min_hits, self.nc = buffer, match_thr, appear_w, min_hits, nc
        self.tracks: list[Track] = []
        self.finished: list[Track] = []
        self.next_id = 1

    def _cost(self, tracks: list[Track], boxes: np.ndarray, embs: np.ndarray | None) -> np.ndarray:
        tb = np.stack([t.kf.box() for t in tracks]) if tracks else np.zeros((0, 4), np.float32)
        biou = iou_matrix(buffered(tb, self.buffer), buffered(boxes, self.buffer))
        cost = 1.0 - biou
        if self.appear_w > 0 and embs is not None and len(tracks) and len(boxes):
            te = np.stack([t.emb if t.emb is not None else np.zeros(embs.shape[1], np.float32) for t in tracks])
            cos = te @ embs.T
            cost = (1 - self.appear_w) * cost + self.appear_w * (1 - cos) / 2
        cost[biou <= 0] = 1e6  # 완충 박스조차 안 겹치면 연관 금지(게이팅)
        return cost

    def _match(self, tracks, boxes, embs):
        if not tracks or len(boxes) == 0:
            return [], list(range(len(tracks))), list(range(len(boxes)))
        c = self._cost(tracks, boxes, embs)
        r, k = linear_sum_assignment(c)
        pairs = [(i, j) for i, j in zip(r, k) if c[i, j] < self.match_thr]
        mt = {i for i, _ in pairs}
        md = {j for _, j in pairs}
        return pairs, [i for i in range(len(tracks)) if i not in mt], [j for j in range(len(boxes)) if j not in md]

    def step(self, frame: int, xywh: np.ndarray, conf: np.ndarray, scores: np.ndarray,
             ego_shift=(0.0, 0.0), embs: np.ndarray | None = None, ego_H: np.ndarray | None = None) -> None:
        for t in self.tracks:
            if ego_H is not None:  # 회전까지 포함한 화면 운동(3×3 호모그래피): 트랙 위치마다 이동량이 다르다
                c = t.kf.x[:2]
                p = ego_H @ np.array([c[0], c[1], 1.0])
                t.kf.predict((p[0] / p[2] - c[0], p[1] / p[2] - c[1]))
            else:
                t.kf.predict(ego_shift)
        hi = conf >= self.high
        lo = (conf >= self.low) & ~hi
        hi_idx, lo_idx = np.where(hi)[0], np.where(lo)[0]
        pairs, un_t, un_d = self._match(self.tracks, xywh[hi_idx], embs[hi_idx] if embs is not None else None)
        updated = set()
        for i, j in pairs:
            self._update(self.tracks[i], frame, hi_idx[j], xywh, conf, scores, embs)
            updated.add(i)
        rest = [self.tracks[i] for i in un_t]
        pairs2, un_t2, _ = self._match(rest, xywh[lo_idx], None)
        for i, j in pairs2:
            self._update(rest[i], frame, lo_idx[j], xywh, conf, scores, embs)
            updated.add(self.tracks.index(rest[i]))
        survivors = []
        for i, t in enumerate(self.tracks):
            if i not in updated:
                t.miss += 1
                t.record(frame, t.kf.box(), 0.0, np.zeros(self.nc), False)
            if t.miss <= self.max_miss:
                survivors.append(t)
            elif t.hits >= self.min_hits:
                self.finished.append(t)
        self.tracks = survivors
        for j in un_d:
            d = hi_idx[j]
            if conf[d] >= self.new:
                t = Track(self.next_id, KalmanBox(xywh[d]))
                self.next_id += 1
                t.record(frame, xywh[d], conf[d], scores[d], True)
                if embs is not None:
                    t.emb = embs[d].copy()
                self.tracks.append(t)

    def _update(self, t: Track, frame, d, xywh, conf, scores, embs):
        t.kf.update(xywh[d])
        t.hits += 1
        t.miss = 0
        t.record(frame, xywh[d], conf[d], scores[d], True)
        if embs is not None:  # 외형 임베딩은 지수이동평균으로 갱신(EMA) 후 정규화
            e = embs[d] if t.emb is None else 0.9 * t.emb + 0.1 * embs[d]
            t.emb = e / (np.linalg.norm(e) + 1e-9)

    def results(self) -> list[dict]:
        alive = [t for t in self.tracks if t.hits >= self.min_hits]
        return [t.as_dict() for t in self.finished + alive]


def run_tracker(det: dict, ego_shifts: np.ndarray, stride: int, tracker_kw: dict | None = None,
                emb_by_det: np.ndarray | None = None) -> list[dict]:
    """검출 캐시(npz 내용)와 프레임별 카메라 이동으로 클립 하나를 추적."""
    trk = Tracker(**(tracker_kw or {}))
    frames = det["frame"]
    n = int(det["n_frames"])
    for f in range(0, n, stride):
        m = frames == f
        lo = max(1, f - stride + 1)
        shift = ego_shifts[lo:f + 1].sum(0) if f > 0 else np.zeros(2)  # 이전 처리 프레임 → 현재 사이 누적 이동
        trk.step(f, det["xywh"][m], det["conf"][m], det["scores"][m], tuple(shift),
                 emb_by_det[m] if emb_by_det is not None else None)
    return trk.results()


def run_tracker_h(det: dict, cum_H: np.ndarray, stride: int, tracker_kw: dict | None = None) -> list[dict]:
    """run_tracker와 같되 카메라 운동을 누적 호모그래피 cum_H[t](첫 프레임 → t 프레임)로 받는다(로봇개 실험)."""
    trk = Tracker(**(tracker_kw or {}))
    frames = det["frame"]
    n = int(det["n_frames"])
    prev = None
    for f in range(0, n, stride):
        m = frames == f
        Hs = None if prev is None else cum_H[f] @ np.linalg.inv(cum_H[prev])
        trk.step(f, det["xywh"][m], det["conf"][m], det["scores"][m], (0.0, 0.0), None, Hs)
        prev = f
    return trk.results()
