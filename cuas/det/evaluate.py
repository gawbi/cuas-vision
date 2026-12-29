"""검출 성능 평가 — 클래스·거리 구간·센서·출처별 AP와 F1.

Ultralytics 기본 val은 전체/클래스별 mAP만 주므로, 거리 구간별 분석을 위해 직접 구현한다.
- AP: COCO 방식 101점 보간. IoU 0.5에서 mAP50, 0.5:0.95 평균으로 mAP50-95.
- 매칭: 신뢰도 높은 검출부터, 같은 프레임·같은 클래스의 아직 안 쓴 GT 중 IoU 최대(≥임계)와 짝지음.
- F1: 내부 검증 세트에서 고른 단일 신뢰도 임계값으로 P/R/F1 계산(테스트에서 임계값을 고르면 낙관적).
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from ..common import CACHE_DIR, CLASS_TO_ID, CLASSES, load_json
from ..data.labels import SLOT_CLASSES

IOU_THRS = np.linspace(0.5, 0.95, 10)


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """xywh 박스 집합 a(N,4), b(M,4)의 IoU 행렬(N,M)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    ax1, ay1, ax2, ay2 = a[:, 0], a[:, 1], a[:, 0] + a[:, 2], a[:, 1] + a[:, 3]
    bx1, by1, bx2, by2 = b[:, 0], b[:, 1], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    iw = np.clip(np.minimum(ax2[:, None], bx2[None]) - np.maximum(ax1[:, None], bx1[None]), 0, None)
    ih = np.clip(np.minimum(ay2[:, None], by2[None]) - np.maximum(ay1[:, None], by1[None]), 0, None)
    inter = iw * ih
    union = (a[:, 2] * a[:, 3])[:, None] + (b[:, 2] * b[:, 3])[None] - inter
    return inter / np.maximum(union, 1e-9)


def gt_for_clip(clip_id: str) -> list[np.ndarray]:
    """프레임별 GT 배열(N,5): x, y, w, h, class_id(CLASSES 순서)."""
    frames = load_json(CACHE_DIR / "labels" / f"{clip_id}.json")["frames"]
    out = []
    for objs in frames:
        arr = np.array([[o[0], o[1], o[2], o[3], CLASS_TO_ID[SLOT_CLASSES[int(o[4])]]] for o in objs], np.float32)
        out.append(arr.reshape(-1, 5))
    return out


def collect(clips: list[str], det_dir, eval_stride: int) -> list[dict]:
    """평가 프레임(eval_stride 간격)마다 GT와 검출을 모은다."""
    items = []
    for cid in clips:
        gts = gt_for_clip(cid)
        d = np.load(det_dir / f"{cid}.npz")
        by_frame = defaultdict(list)
        for i, f in enumerate(d["frame"]):
            by_frame[int(f)].append(i)
        for f in range(0, len(gts), eval_stride):
            idx = by_frame.get(f, [])
            items.append({"clip": cid, "frame": f, "gt": gts[f],
                          "box": d["xywh"][idx].reshape(-1, 4), "conf": d["conf"][idx], "cls": d["cls"][idx]})
    return items


def _ap101(rec: np.ndarray, prec: np.ndarray) -> float:
    """COCO 101점 보간 AP: 재현율 임계 r(0,0.01,…,1)마다 'r 이상 재현율에서의 최대 정밀도'의 평균."""
    if len(rec) == 0:
        return 0.0
    env = np.flip(np.maximum.accumulate(np.flip(prec)))   # 정밀도 포락선(오른쪽 최대값)
    thr = np.linspace(0, 1, 101)
    idx = np.searchsorted(rec, thr, side="left")
    vals = np.where(idx < len(env), env[np.minimum(idx, len(env) - 1)], 0.0)
    return float(vals.mean())


def average_precision(items: list[dict], cls_id: int) -> dict:
    """클래스 하나의 AP(IoU 0.5..0.95 각각)와 PR 곡선 요소."""
    n_gt = sum(int((it["gt"][:, 4] == cls_id).sum()) for it in items)
    if n_gt == 0:
        return {"n_gt": 0}
    confs, tps = [], []
    for it in items:
        dm = it["cls"] == cls_id
        if not dm.any():
            continue
        gm = it["gt"][:, 4] == cls_id
        dbox, dconf = it["box"][dm], it["conf"][dm]
        order = np.argsort(-dconf)
        dbox, dconf = dbox[order], dconf[order]
        ious = iou_matrix(dbox, it["gt"][gm, :4])
        tp = np.zeros((len(dbox), len(IOU_THRS)), bool)
        for t, thr in enumerate(IOU_THRS):
            used = np.zeros(ious.shape[1], bool)
            for i in range(len(dbox)):
                if ious.shape[1] == 0:
                    break
                cand = np.where(~used & (ious[i] >= thr))[0]
                if len(cand):
                    j = cand[np.argmax(ious[i, cand])]
                    used[j] = True
                    tp[i, t] = True
        confs.append(dconf)
        tps.append(tp)
    if not confs:
        return {"n_gt": n_gt, "ap": np.zeros(len(IOU_THRS)), "conf": np.zeros(0), "tp": np.zeros((0, len(IOU_THRS)))}
    conf = np.concatenate(confs)
    tp = np.concatenate(tps)
    order = np.argsort(-conf)
    conf, tp = conf[order], tp[order]
    ctp = np.cumsum(tp, 0)
    cfp = np.cumsum(~tp, 0)
    rec = ctp / n_gt
    prec = ctp / np.maximum(ctp + cfp, 1e-9)
    ap = np.array([_ap101(rec[:, t], prec[:, t]) for t in range(len(IOU_THRS))])
    return {"n_gt": n_gt, "ap": ap, "conf": conf, "tp": tp}


def prf_at(res: dict, thr: float) -> tuple[float, float, float]:
    """IoU 0.5 기준, 신뢰도 thr 이상 검출만 셀 때의 P, R, F1."""
    if res.get("n_gt", 0) == 0 or len(res.get("conf", [])) == 0:
        return 0.0, 0.0, 0.0
    keep = res["conf"] >= thr
    tp = int(res["tp"][keep, 0].sum())
    fp = int(keep.sum()) - tp
    p = tp / max(tp + fp, 1)
    r = tp / res["n_gt"]
    return p, r, 2 * p * r / max(p + r, 1e-9)


def best_f1_threshold(items: list[dict]) -> float:
    """검증 세트에서 클래스 평균 F1이 최대인 신뢰도 임계값."""
    per = [average_precision(items, c) for c in range(len(CLASSES))]
    grid = np.linspace(0.05, 0.9, 35)
    scores = [np.mean([prf_at(r, t)[2] for r in per if r.get("n_gt", 0)]) for t in grid]
    return float(grid[int(np.argmax(scores))])


def summarize(items: list[dict], thr: float) -> dict:
    """클래스별 AP50, AP50-95, P/R/F1 + 평균."""
    out = {"per_class": {}, "n_frames": len(items)}
    aps50, aps, f1s = [], [], []
    for c, name in enumerate(CLASSES):
        r = average_precision(items, c)
        if r.get("n_gt", 0) == 0:
            continue
        p, rc, f1 = prf_at(r, thr)
        out["per_class"][name] = {"n_gt": r["n_gt"], "ap50": float(r["ap"][0]), "ap50_95": float(np.mean(r["ap"])),
                                  "precision": p, "recall": rc, "f1": f1}
        aps50.append(r["ap"][0]); aps.append(np.mean(r["ap"])); f1s.append(f1)
    out.update({"map50": float(np.mean(aps50)) if aps50 else 0.0, "map50_95": float(np.mean(aps)) if aps else 0.0,
                "macro_f1": float(np.mean(f1s)) if f1s else 0.0, "conf_thr": thr})
    return out


def evaluate_detector(m, test_clips: list[str], val_clips: list[str], det_dir, eval_stride: int = 30,
                      val_dir=None) -> dict:
    """전체·센서·거리·출처별 요약. m: manifest(DataFrame). F1 임계값은 내부 검증 클립에서 고른다."""
    val_items = collect(val_clips, val_dir or det_dir, eval_stride) if val_clips else []
    thr = best_f1_threshold(val_items) if val_items else 0.25
    test_items = collect(test_clips, det_dir, eval_stride)
    meta = m.set_index("clip_id")
    res = {"overall": summarize(test_items, thr)}
    for key in ("sensor", "bin", "source"):
        for val in sorted(meta.loc[test_clips, key].unique()):
            sub = [it for it in test_items if meta.at[it["clip"], key] == val]
            res[f"{key}={val}"] = summarize(sub, thr)
    for s in ("IR", "V"):
        for b in ("CLOSE", "MEDIUM", "DISTANT"):
            sub = [it for it in test_items if meta.at[it["clip"], "sensor"] == s and meta.at[it["clip"], "bin"] == b]
            if sub:
                res[f"sensor={s},bin={b}"] = summarize(sub, thr)
    return res
