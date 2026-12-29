"""데이터 감사 요약 — 논문 '문제점과 해결' 절의 수치 근거.

1) 라벨 해독기 비교: 공개 디코더(mcos-decoder) vs 우리 해독기
   - 해독된 프레임 수, 박스 수, 영상 길이와 어긋난 클립 수, 다중 객체 프레임
2) 카메라 운동 편향: 센서×클래스별 '이동 카메라' 클립 비율
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..common import CACHE_DIR, RAW_DIR, load_json, save_json


def decoder_comparison(m: pd.DataFrame) -> dict:
    from mcos_decoder import load_groundtruth

    ref_frames = ref_boxes = ref_mismatch = ref_lost_clips = 0
    ours_frames = ours_boxes = ours_all_objects = multi_frames = other_cls = 0
    for r in m.itertuples():
        ref = load_groundtruth(str(RAW_DIR / r.label))
        ref_frames += len(ref)
        ref_boxes += sum(b is not None for b in ref)
        ref_mismatch += int(len(ref) != r.n_video_frames)
        frames = load_json(CACHE_DIR / "labels" / f"{r.clip_id}.json")["frames"]
        ours_frames += len(frames)
        ours_all_objects += sum(len(f) for f in frames)
        multi_frames += sum(len(f) > 1 for f in frames)
        ours_boxes += int(r.n_boxed)
        other_cls += int(r.other_class_boxes)
        ref_lost_clips += int(sum(b is not None for b in ref) < r.n_boxed)
    return {"video_frames": int(m.n_video_frames.sum()),
            "ref": {"frames": ref_frames, "boxes": ref_boxes, "length_mismatch_clips": ref_mismatch,
                    "clips_losing_boxes": ref_lost_clips},
            "ours": {"frames": ours_frames, "primary_boxes": ours_boxes, "all_objects": ours_all_objects,
                     "multi_object_frames": multi_frames, "other_class_objects": other_cls,
                     "length_mismatch_clips": int((m.label_offset != 0).sum()),
                     "multi_object_clips": int((m.max_objects > 1).sum())}}


def camera_bias(m: pd.DataFrame) -> dict:
    out = {}
    for (s, c), g in m.groupby(["sensor", "cls"]):
        out[f"{s}_{c}"] = {"n": int(len(g)), "moving_frac": float(g.camera_moving.mean()),
                           "ego_total_px_median": float(g.ego_total_px.median())}
    return out


def run_audit(m: pd.DataFrame, out_path) -> dict:
    res = {"decoder": decoder_comparison(m), "camera": camera_bias(m),
           "counts": {f"{s}_{c}_{b}": int(n) for (s, c, b), n in m.groupby(["sensor", "cls", "bin"]).size().items()},
           "youtube": {f"{s}_{c}": int(n) for (s, c), n in m[m.source == "youtube"].groupby(["sensor", "cls"]).size().items()},
           "box_width_px_median_by_bin": {f"{s}_{b}": float(g.w_med.median()) for (s, b), g in m.groupby(["sensor", "bin"])},
           "n_clips": int(len(m)), "n_frames": int(m.n_video_frames.sum())}
    save_json(res, out_path)
    return res
