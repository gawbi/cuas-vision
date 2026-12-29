"""검출 → 추적 → 식별 종단(end-to-end) 파이프라인과 시스템 수준 평가.

1) 검출 캐시 + 카메라 이동으로 클립별 추적(IoU 전용 / 외형 임베딩 결합 두 가지)
2) 표적 1개 클립에서 MOTA·IDF1·커버리지
3) 트랙마다 GT 대조 라벨(클래스 또는 clutter)
4) 트랙 토큰(크롭→임베딩, 운동학, 밝기, 센서) → Track Transformer 판정 vs 검출기 점수 평균(투표)
5) 오경보: 드론이 아닌 트랙(새·항공기·헬기·clutter)을 '드론'이라 한 횟수 /분
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..common import CACHE_DIR, CLASS_TO_ID, FPS, RAW_DIR, SENSOR_SIZE, get_logger, save_json
from ..data.labels import primary_track
from ..det.evaluate import gt_for_clip
from ..embed.crops import crops_for_frames
from ..embed.model import EmbedNet
from ..embed.train import embed_crops
from ..common import load_json
from .metrics import label_track, single_target_mot
from .tracker import run_tracker

log = get_logger()
DRONE = CLASS_TO_ID["DRONE"]


def detection_embeddings(row: dict, det: dict, net: EmbedNet, device: str) -> np.ndarray:
    """검출 박스마다 외형 임베딩(외형 결합 추적용)."""
    req: dict[int, list] = {}
    for i, f in enumerate(det["frame"]):
        req.setdefault(int(f), []).append(det["xywh"][i])
    got = crops_for_frames(RAW_DIR / row["video"], req)
    crops = np.zeros((len(det["frame"]), 32, 32, 3), np.uint8)
    pos = {f: 0 for f in req}
    for i, f in enumerate(det["frame"]):
        f = int(f)
        if f in got:
            crops[i] = got[f][pos[f]][0]
            pos[f] += 1
    return embed_crops(net, crops, device) if len(crops) else np.zeros((0, 128), np.float32)


def track_items(row: dict, tracks: list[dict], net: EmbedNet, ego_cum: np.ndarray, device: str) -> list[dict]:
    """트랙 → 식별 모델 입력 사전(GT 궤적과 같은 형식)."""
    req: dict[int, list] = {}
    for t in tracks:
        for f, b, mt in zip(t["frames"], t["boxes"], t["matched"]):
            if mt:
                req.setdefault(int(f), []).append(b)
    got = crops_for_frames(RAW_DIR / row["video"], req)
    pos = {f: 0 for f in req}
    items = []
    for t in tracks:
        T = len(t["frames"])
        crops = np.zeros((T, 32, 32, 3), np.uint8)
        stats = np.zeros((T, 6), np.float32)
        for i, (f, mt) in enumerate(zip(t["frames"], t["matched"])):
            f = int(f)
            if mt and f in got:
                crops[i], stats[i] = got[f][pos[f]]
                pos[f] += 1
        emb = np.zeros((T, 128), np.float32)
        idx = np.where(t["matched"])[0]
        if len(idx):
            emb[idx] = embed_crops(net, crops[idx], device)
        boxes = t["boxes"].astype(np.float32).copy()
        boxes[~t["matched"]] = np.nan
        items.append({"clip": row["clip_id"], "sensor": row["sensor"], "boxes": boxes, "present": t["matched"].copy(),
                      "stats": stats, "ego": ego_cum[np.minimum(t["frames"], len(ego_cum) - 1)].astype(np.float32),
                      "emb": emb, "det_scores": t["scores"], "tid": t["tid"], "frames": t["frames"]})
    return items


def run_pipeline(m: pd.DataFrame, fold: int, det_dir: Path, embed_dir: Path, temporal_dir: Path, out_dir: Path,
                 stride: int = 3, device: str = "cpu") -> dict:
    from ..temporal.models import TrackTransformer
    from ..temporal.train import make_batch

    out_dir.mkdir(parents=True, exist_ok=True)
    test = m[m.fold == fold]
    net_cls = EmbedNet().to(device); net_cls.load_state_dict(torch.load(embed_dir / "class" / f"fold{fold}.pt", map_location=device)); net_cls.eval()
    inst_path = embed_dir / "instance" / f"fold{fold}.pt"
    net_inst = None
    if inst_path.exists():
        net_inst = EmbedNet().to(device); net_inst.load_state_dict(torch.load(inst_path, map_location=device)); net_inst.eval()
    ck = torch.load(temporal_dir / "main" / "transformer" / f"fold{fold}" / "model.pt", map_location=device, weights_only=False)
    from ..temporal.features import FEAT_DIM, feature_mask
    tt = TrackTransformer(FEAT_DIM, 4).to(device); tt.load_state_dict(ck["state"]); tt.eval()
    mu, sd, fmask = ck["mu"], ck["sd"], feature_mask(ck["kind"])
    mot = {"iou": [], "appearance": []}
    rows_out = []
    for r in test.to_dict("records"):
        det = dict(np.load(det_dir / f"{r['clip_id']}.npz"))
        ego = np.load(CACHE_DIR / "ego" / f"{r['clip_id']}.npz")
        gt = gt_for_clip(r["clip_id"])
        frames = load_json(CACHE_DIR / "labels" / f"{r['clip_id']}.json")["frames"]
        prim = primary_track(frames, r["cls"])
        eval_frames = list(range(0, int(det["n_frames"]), stride))
        tracks = run_tracker(det, ego["shifts"], stride)
        variants = {"iou": tracks}
        if net_inst is not None:
            embs = detection_embeddings(r, det, net_inst, device)
            variants["appearance"] = run_tracker(det, ego["shifts"], stride, {"appear_w": 0.3}, embs)
        if r["max_objects"] == 1:
            for k, tr in variants.items():
                mot[k].append(single_target_mot(tr, prim, eval_frames))
        items = track_items(r, tracks, net_cls, ego["cum"], device)
        for it in items:
            lab = label_track({"frames": it["frames"], "boxes": np.nan_to_num(it["boxes"]), "matched": it["present"]},
                              gt, CLASS_TO_ID[r["cls"]])
            X, V = make_batch([it], mu, sd, fmask, ck["compensate"])
            with torch.no_grad():
                p_tt = tt(X.to(device), V.to(device))[0].softmax(-1).cpu().numpy()
            sc = it["det_scores"][it["present"]]
            vote = sc.mean(0) / max(sc.mean(0).sum(), 1e-9) if len(sc) else np.full(4, 0.25)
            rows_out.append({"clip": r["clip_id"], "sensor": r["sensor"], "bin": r["bin"], "tid": it["tid"],
                             "label": lab["label"], "n_steps": int(len(it["frames"])), "n_matched": lab["n_matched"],
                             "duration_s": len(it["frames"]) * stride / FPS,
                             "p_tt": p_tt[-1].tolist(), "p_vote": vote.tolist(),
                             "p_tt_1s": p_tt[min(9, len(p_tt) - 1)].tolist()})
    df = pd.DataFrame(rows_out)
    df.to_json(out_dir / "tracks.jsonl", orient="records", lines=True, force_ascii=False)
    minutes = test.n_video_frames.sum() / FPS / 60
    res = {"n_tracks": int(len(df)), "video_minutes": float(minutes)}
    for k, v in mot.items():
        if v:
            res[f"mot_{k}"] = {key: float(np.mean([x[key] for x in v])) for key in ("mota", "idf1", "coverage", "idsw", "n_tracks")}
            res[f"mot_{k}"]["n_clips"] = len(v)
    for name, col in (("transformer", "p_tt"), ("transformer_1s", "p_tt_1s"), ("detector_vote", "p_vote")):
        if df.empty:
            break
        P = np.stack(df[col].values)
        pred = P.argmax(1)
        lab = df.label.values
        real = lab >= 0
        bacc = float(np.mean([np.mean(pred[real & (lab == c)] == c) for c in range(4) if (real & (lab == c)).any()]))
        false_drone = int(((pred == DRONE) & (lab != DRONE)).sum())
        res[name] = {"track_bacc": bacc, "false_drone_tracks": false_drone,
                     "false_alarms_per_min": false_drone / max(minutes, 1e-9),
                     "drone_track_recall": float(np.mean(pred[lab == DRONE] == DRONE)) if (lab == DRONE).any() else None,
                     "clutter_called_drone": int(((pred == DRONE) & (lab == -1)).sum())}
    res["track_labels"] = {str(k): int(v) for k, v in df.label.value_counts().items()} if not df.empty else {}
    save_json(res, out_dir / "metrics.json")
    return res
