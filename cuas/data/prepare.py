"""데이터 준비 단계: 다운로드 → manifest → 라벨 해독 → 정렬 검사 → 카메라 운동 감사.

결과물
  data/cache/labels/<clip>.json   프레임별 객체 [x, y, w, h, slot] (0-기준 좌표)
  data/cache/ego/<clip>.npz       프레임별 카메라 이동, 누적 이동, 신뢰도
  data/cache/manifest.csv         클립별 메타데이터 + 감사 지표(분할·분석에 사용)
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from ..common import CACHE_DIR, RAW_DIR, SENSOR_SIZE, get_logger, load_json, save_json
from .download import download_clips, download_description
from .egomotion import estimate_clip_egomotion
from .labels import SLOT_CLASSES, decode_label_file, primary_track
from .manifest import build_manifest

log = get_logger()


def _process_clip(row: dict) -> dict:
    """클립 하나: 라벨 해독 + 영상 프레임 수 + 카메라 운동. (프로세스 풀에서 실행)"""
    cid, sensor, cls = row["clip_id"], row["sensor"], row["cls"]
    W, H = SENSOR_SIZE[sensor]
    lab_path = CACHE_DIR / "labels" / f"{cid}.json"
    ego_path = CACHE_DIR / "ego" / f"{cid}.npz"
    if lab_path.exists():
        lab = load_json(lab_path)
    else:
        lab = decode_label_file(RAW_DIR / row["label"], W, H)
        lab["clip_id"] = cid
        save_json(lab, lab_path)
    frames = lab["frames"]
    if ego_path.exists():
        ego = dict(np.load(ego_path, allow_pickle=True))
        summary = ego["summary"].item()
        n_video = int(ego["n_frames"])
    else:
        e = estimate_clip_egomotion(str(RAW_DIR / row["video"]), frames, (W, H))
        ego_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(ego_path, shifts=e["shifts"], cum=e["cum"], response=e["response"],
                            texture=e["texture"], n_frames=e["n_frames"], summary=np.array(e["summary"], dtype=object))
        summary, n_video = e["summary"], e["n_frames"]
    track = primary_track(frames, cls)
    boxed = [b for b in track if b is not None]
    widths = np.array([b[2] for b in boxed]) if boxed else np.array([np.nan])
    heights = np.array([b[3] for b in boxed]) if boxed else np.array([np.nan])
    n_obj = [len(f) for f in frames]
    slot = SLOT_CLASSES.index(cls)
    other = sum(1 for f in frames for o in f if o[4] != slot)
    return {
        "clip_id": cid,
        "n_video_frames": n_video,
        "n_label_frames": lab["n_label_frames"],
        "label_offset": lab["n_label_frames"] - n_video,
        "n_boxed": len(boxed),
        "boxed_frac": len(boxed) / max(1, len(track)),
        "max_objects": max(n_obj) if n_obj else 0,
        "multi_obj_frac": float(np.mean([k > 1 for k in n_obj])) if n_obj else 0.0,
        "other_class_boxes": other,
        "w_med": float(np.nanmedian(widths)),
        "h_med": float(np.nanmedian(heights)),
        "w_min": float(np.nanmin(widths)),
        **summary,
    }


def prepare(workers: int = 2, clip_ids: list[str] | None = None) -> pd.DataFrame:
    download_description()
    m = build_manifest()
    if clip_ids is not None:
        m = m[m.clip_id.isin(clip_ids)].reset_index(drop=True)
    res = download_clips(m.clip_id.tolist())
    if res["failed"]:
        raise RuntimeError(f"다운로드 실패 {len(res['failed'])}개 — 다시 실행하세요")
    rows = m.to_dict("records")
    log.info(f"라벨 해독·카메라 운동 감사: {len(rows)}개 클립 (프로세스 {workers}개)")
    with ProcessPoolExecutor(workers) as ex:
        stats = list(ex.map(_process_clip, rows, chunksize=8))
    st = pd.DataFrame(stats)
    out = m.merge(st, on="clip_id")
    # 카메라 운동 플래그: 프레임당 0.5px 넘게 움직인 프레임이 10% 이상이면 '이동 카메라' 클립
    out["camera_moving"] = (out["ego_moving_frac"] > 0.10).astype(int)
    # 라벨-영상 길이 불일치 플래그(±2프레임 넘으면 정렬 의심)
    out["label_mismatch"] = (out["label_offset"].abs() > 2).astype(int)
    out["usable"] = ((out["n_boxed"] >= 30) & (out["label_mismatch"] == 0)).astype(int)
    (CACHE_DIR).mkdir(parents=True, exist_ok=True)
    out.to_csv(CACHE_DIR / "manifest.csv", index=False)
    log.info(f"manifest 저장: {len(out)}개, 사용 가능 {int(out.usable.sum())}개, 이동 카메라 {int(out.camera_moving.sum())}개")
    return out


if __name__ == "__main__":  # Windows의 spawn 방식 멀티프로세싱을 위한 가드
    prepare()
