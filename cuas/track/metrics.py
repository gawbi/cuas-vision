"""추적 평가 지표와 트랙 라벨링.

- 라벨에는 객체 ID가 없으므로, ID 기반 지표(IDF1·ID 전환)는 '표적이 1개뿐인 클립'에서만 계산한다.
- MOTA = 1 − (FN + FP + IDSW) / GT,   IDF1 = 2·IDTP / (2·IDTP + IDFP + IDFN)
- IoU 0.3 기준(라벨 박스가 넉넉하고 표적이 작아 0.5는 과하게 엄격)
"""
from __future__ import annotations

import numpy as np

from ..det.evaluate import iou_matrix

MATCH_IOU = 0.3


def label_track(track: dict, gt_frames: list[np.ndarray], clip_cls_id: int) -> dict:
    """트랙을 GT와 대조해 클래스 라벨을 붙인다.

    매칭된(검출로 갱신된) 프레임의 절반 이상이 GT 객체와 IoU ≥ 0.3이면 그 객체들의 다수 클래스,
    아니면 'clutter'(배경 오검출로 생긴 가짜 트랙 → 오경보 측정에 쓰는 5번째 클래스).
    """
    hits, classes = 0, []
    idx = np.where(track["matched"])[0]
    for i in idx:
        f = int(track["frames"][i])
        gt = gt_frames[f] if f < len(gt_frames) else np.zeros((0, 5))
        if len(gt) == 0:
            continue
        ious = iou_matrix(track["boxes"][i][None], gt[:, :4])[0]
        j = int(np.argmax(ious))
        if ious[j] >= MATCH_IOU:
            hits += 1
            classes.append(int(gt[j, 4]))
    frac = hits / max(1, len(idx))
    if frac >= 0.5 and classes:
        lab = int(np.bincount(classes).argmax())
    else:
        lab = -1  # clutter
    return {"label": lab, "gt_overlap": frac, "n_matched": int(len(idx))}


def single_target_mot(tracks: list[dict], gt_primary: list, eval_frames: list[int]) -> dict:
    """표적 1개 클립의 MOTA·IDF1·ID 전환·커버리지."""
    out_by_frame: dict[int, list[tuple[int, np.ndarray]]] = {}
    for t in tracks:
        for f, b, mt in zip(t["frames"], t["boxes"], t["matched"]):
            if mt:
                out_by_frame.setdefault(int(f), []).append((t["tid"], b))
    gt_n = fn = fp = idsw = 0
    last_id = None
    per_track_tp: dict[int, int] = {}
    n_out = 0
    for f in eval_frames:
        outs = out_by_frame.get(f, [])
        n_out += len(outs)
        g = gt_primary[f] if f < len(gt_primary) else None
        if g is None:
            fp += len(outs)
            continue
        gt_n += 1
        if not outs:
            fn += 1
            continue
        ious = iou_matrix(np.stack([b for _, b in outs]), np.asarray(g, np.float32)[None])[:, 0]
        j = int(np.argmax(ious))
        if ious[j] >= MATCH_IOU:
            tid = outs[j][0]
            per_track_tp[tid] = per_track_tp.get(tid, 0) + 1
            if last_id is not None and tid != last_id:
                idsw += 1
            last_id = tid
            fp += len(outs) - 1
        else:
            fn += 1
            fp += len(outs)
    idtp = max(per_track_tp.values()) if per_track_tp else 0
    idfn = gt_n - idtp
    idfp = n_out - idtp
    return {"gt": gt_n, "fn": fn, "fp": fp, "idsw": idsw,
            "mota": 1 - (fn + fp + idsw) / max(gt_n, 1),
            "idf1": 2 * idtp / max(2 * idtp + idfp + idfn, 1),
            "coverage": idtp / max(gt_n, 1), "n_tracks": len(tracks)}
