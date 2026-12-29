"""정답(GT) 표적 궤적 캐시 — 식별·예측·짐벌 실험의 공통 입력.

10Hz(3프레임 간격)로 주 표적 박스, 32×32 크롭, 밝기 통계, 카메라 누적 이동을 저장한다.
  data/cache/gt_tracks/<clip>.npz
    frames(T,)  boxes(T,4: x,y,w,h; 없으면 NaN)  present(T,)  crops(T,32,32,3)  stats(T,6)  ego_cum(T,2)
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from ..common import CACHE_DIR, RAW_DIR, get_logger, load_json
from ..embed.crops import CROP, N_STATS, crops_for_frames
from .labels import primary_track

log = get_logger()
TRACK_STRIDE = 3


def _build(row: dict) -> str:
    cid = row["clip_id"]
    dst = CACHE_DIR / "gt_tracks" / f"{cid}.npz"
    if dst.exists():
        return cid
    frames = load_json(CACHE_DIR / "labels" / f"{cid}.json")["frames"]
    prim = primary_track(frames, row["cls"])
    ego = np.load(CACHE_DIR / "ego" / f"{cid}.npz")
    cum = ego["cum"]
    fidx = np.arange(0, len(prim), TRACK_STRIDE)
    req = {int(f): [np.asarray(prim[f], np.float32)] for f in fidx if prim[f] is not None}
    got = crops_for_frames(RAW_DIR / row["video"], req)
    T = len(fidx)
    boxes = np.full((T, 4), np.nan, np.float32)
    crops = np.zeros((T, CROP, CROP, 3), np.uint8)
    stats = np.zeros((T, N_STATS), np.float32)
    present = np.zeros(T, bool)
    for i, f in enumerate(fidx):
        if int(f) in got:
            boxes[i] = prim[f]
            crops[i], stats[i] = got[int(f)][0]
            present[i] = True
    ego_cum = cum[np.minimum(fidx, len(cum) - 1)].astype(np.float32)
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst, frames=fidx.astype(np.int32), boxes=boxes, present=present, crops=crops,
                        stats=stats, ego_cum=ego_cum)
    return cid


def build_gt_tracks(m: pd.DataFrame, workers: int = 2) -> None:
    rows = m.to_dict("records")
    with ProcessPoolExecutor(workers) as ex:
        list(ex.map(_build, rows, chunksize=8))
    log.info(f"GT 궤적 캐시 완료: {len(rows)}개 클립")


def load_gt_track(clip_id: str) -> dict:
    return dict(np.load(CACHE_DIR / "gt_tracks" / f"{clip_id}.npz"))
