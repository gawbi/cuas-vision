"""로봇개 탑재 시나리오 실험 — 보행 흔들림 수준 × 카메라 운동 보정 방법.

(감시 센서의 강건성 평가다. 무기 조준과는 무관하다.)
고정 카메라 테스트 클립마다, 흔들림 수준 L(피치 진폭, 도)마다:
 1) 30fps 모든 프레임을 회전 호모그래피로 흔들고(노출 중 회전 블러 포함) GT 박스도 같은 변환으로 옮긴다.
 2) 10Hz 프레임에서 검출 — 학습된 fold 검출기를 그대로 쓴다(흔들린 영상으로 재학습하지 않음 → 강건성 평가).
 3) 카메라 운동(첫 프레임 → t 프레임의 누적 호모그래피 Ĉ_t) 추정 7가지
      none        : 보정 없음
      image       : 위상상관(본 파이프라인과 같은 방식, 병진만; 평평한 하늘처럼 신뢰도가 낮으면 0으로 둔다)
      imu         : 자이로 적분(회전 3축; 정지 보정 후 남은 바이어스 0.05°/s 때문에 천천히 표류)
      fusion      : 상보 필터 — 영상의 저주파 + IMU의 고주파(τ = 3초), 회전은 IMU
      imu_poor / fusion_poor : 보정 안 한 저가 IMU(바이어스 0.5°/s)일 때 — IMU 품질 민감도
      oracle      : 실제 흔들림(상한선)
 4) 방법마다 추적(MOTA·IDF1) → Track Transformer 식별(트랙 균형정확도·오경보/분)
    → GT 궤적 1초 예측(ADE·FDE) → 로봇 위 PTZ 짐벌(관측 지연 200ms, 줌 화면 안 유지율)
짐벌 좌표 규약: 명령 g는 '추정 좌표계'에서 정해지고, 실제 시선은 C_t⁻¹(Ĉ_t(g)) (참 좌표계).
  → 같은 추정 오차가 관측과 지향에 함께 들어가면 상쇄되고, 지연 동안의 '오차 변화'만 남는다.
"""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from ..common import CACHE_DIR, CLASS_TO_ID, FPS, RAW_DIR, SENSOR_SIZE, get_logger, load_json, save_json, stable_seed
from ..data.egomotion import WORK_SIZE, _mask_targets
from ..data.gt_tracks import load_gt_track
from ..data.labels import primary_track
from ..det import evaluate as E
from ..det.infer import Detector
from ..embed.crops import _crop, _stats
from ..embed.model import EmbedNet
from ..embed.train import embed_crops
from ..forecast.baselines import kalman_cv
from ..forecast.data import OBS, PRED, WIN_STRIDE, _fill_small_gaps
from ..forecast.models import FORECASTERS
from ..forecast.train import _scale_past
from ..ptz.sim import GAIN, VMAX, ZOOM_W
from ..temporal.features import FEAT_DIM, feature_mask
from ..temporal.models import TrackTransformer
from ..temporal.train import make_batch
from ..track.metrics import label_track, single_target_mot
from ..track.tracker import run_tracker_h
from .gait import GaitConfig, GaitShake, Gyro, camera_K, homography, translation, warp_boxes, warp_points

log = get_logger()
METHODS = ["none", "image", "imu", "fusion", "imu_poor", "fusion_poor", "oracle"]
DRONE = CLASS_TO_ID["DRONE"]
RESP_MIN = 0.05   # 위상상관 신뢰도 하한(본 파이프라인과 같음)
LAT = 2           # 짐벌 관측 지연 200ms = 10Hz 2스텝


# ---------------------------------------------------------------------------
# 1) 흔들린 클립 만들기 + 검출 + 카메라 운동 추정
# ---------------------------------------------------------------------------
def _complementary(C_imu: np.ndarray, cum_img: np.ndarray, ctr: np.ndarray, tau: float) -> np.ndarray:
    """상보 필터: 화면 중심의 누적 병진 = 영상의 저주파 + IMU의 고주파, 회전(롤)은 IMU 그대로.
    d_f = LPF(d_img) + (d_imu − LPF(d_imu)),  LPF = 1차 저역통과(시간상수 τ)
    → IMU 바이어스 표류(느림)는 영상이 잡고, 걸음마다의 빠른 흔들림과 평평한 하늘 구간은 IMU가 맡는다."""
    d_imu = np.stack([warp_points(Ci, ctr[None])[0] - ctr for Ci in C_imu])
    a = (1.0 / FPS) / (tau + 1.0 / FPS)
    lp_img, lp_imu = cum_img[0].astype(np.float64), d_imu[0].copy()
    out = []
    for k in range(len(C_imu)):
        lp_img = lp_img + a * (cum_img[k] - lp_img)
        lp_imu = lp_imu + a * (d_imu[k] - lp_imu)
        d_f = lp_img + d_imu[k] - lp_imu
        out.append(translation(*(d_f - d_imu[k])) @ C_imu[k])
    return np.stack(out)


def shake_clip(r: dict, level: float, det: Detector, stride: int, cfg: GaitConfig, batch: int = 16) -> dict:
    W, Hh = SENSOR_SIZE[r["sensor"]]
    K = camera_K(W, Hh)
    n = int(r["n_video_frames"])
    rng = np.random.default_rng(stable_seed("robot", r["clip_id"], level))
    shake = GaitShake(level, n / FPS, rng, cfg)
    gyro = Gyro(shake, n / FPS, rng)
    gyro_poor = Gyro(shake, n / FPS, np.random.default_rng(stable_seed("robot-poor-imu", r["clip_id"], level)),
                     bias_dps=cfg.gyro_bias_poor_dps)
    gts = E.gt_for_clip(r["clip_id"])
    scale = WORK_SIZE[0] / W
    win = cv2.createHanningWindow(WORK_SIZE, cv2.CV_32F)
    cap = cv2.VideoCapture(str(RAW_DIR / r["video"]))
    frames, shifts, resp, tex, Ht = {}, [np.zeros(2)], [1.0], [], []
    prev, t = None, 0
    while t < n:
        ok, img = cap.read()
        if not ok:
            break
        Htr = shake.H(t / FPS, K)
        Ht.append(Htr)
        sh = shake.render(img, t / FPS, K)
        gray = cv2.cvtColor(sh, cv2.COLOR_BGR2GRAY) if sh.ndim == 3 else sh
        g = cv2.resize(gray, WORK_SIZE, interpolation=cv2.INTER_AREA) if gray.shape[1] != WORK_SIZE[0] else gray
        boxes = []
        if t < len(gts) and len(gts[t]):
            b, k = warp_boxes(Htr, gts[t][:, :4], W, Hh)
            boxes = [bb for bb, kk in zip(b, k) if kk]
        g = _mask_targets(g.astype(np.float32), boxes, scale)   # 표적은 가리고 배경으로만(본 파이프라인과 같음)
        tex.append(float(np.mean(np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0))) + np.mean(np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1)))))
        if prev is not None:
            (dx, dy), rr = cv2.phaseCorrelate(prev, g, win)
            shifts.append(np.array([dx / scale, dy / scale]))
            resp.append(float(rr))
        prev = g
        if t % stride == 0:
            frames[t] = sh
        t += 1
    cap.release()
    n = t
    Htrue = np.stack(Ht)
    shifts, resp = np.stack(shifts[:n]), np.array(resp[:n])
    ok = resp >= RESP_MIN
    cum = np.cumsum(np.where(ok[:, None], shifts, 0.0), 0)
    C = {"none": np.tile(np.eye(3), (n, 1, 1)),
         "image": np.stack([translation(*c) for c in cum]),
         "oracle": Htrue @ np.linalg.inv(Htrue[0])}
    ts = np.arange(n) / FPS
    for name, gy in (("imu", gyro), ("imu_poor", gyro_poor)):
        Hg = np.stack([homography(a, K) for a in gy.angles(ts)])
        C[name] = Hg @ np.linalg.inv(Hg[0])
        C[name.replace("imu", "fusion")] = _complementary(C[name], cum, np.array([W / 2, Hh / 2]), cfg.fusion_tau_s)
    # 검출(10Hz 흔들린 프레임)
    keys = sorted(frames)
    rows = {"frame": [], "xywh": [], "conf": [], "cls": [], "scores": []}
    for i in range(0, len(keys), batch):
        ks = keys[i:i + batch]
        for f, res in zip(ks, det([frames[f] for f in ks])):
            rows["frame"].append(np.full(len(res["conf"]), f, np.int32))
            for key in ("xywh", "conf", "cls", "scores"):
                rows[key].append(res[key])
    dd = {k: (np.concatenate(v) if v else np.zeros((0,) if k in ("frame", "conf", "cls") else (0, 4))) for k, v in rows.items()}
    if dd["scores"].ndim == 1:
        dd["scores"] = dd["scores"].reshape(-1, 4)
    dd["n_frames"], dd["stride"] = np.int32(n), np.int32(stride)
    # 흔들린 GT(평가 프레임)와 주 표적
    gt_s = [np.zeros((0, 5), np.float32) for _ in range(n)]
    for f in keys:
        if f < len(gts) and len(gts[f]):
            b, k = warp_boxes(Htrue[f], gts[f][:, :4], W, Hh)
            gt_s[f] = np.c_[b[k], gts[f][k, 4]].astype(np.float32)
    prim = primary_track(load_json(CACHE_DIR / "labels" / f"{r['clip_id']}.json")["frames"], r["cls"])
    prim_s = [None] * n
    for f in keys:
        if f < len(prim) and prim[f] is not None:
            b, k = warp_boxes(Htrue[f], np.asarray(prim[f], np.float32)[None], W, Hh)
            prim_s[f] = b[0] if k[0] else None
    return {"W": W, "H": Hh, "n": n, "frames": frames, "det": dd, "C": C, "Htrue": Htrue, "gt_s": gt_s,
            "prim_s": prim_s, "resp_ok": ok, "texture": float(np.mean(tex)) if tex else 0.0, "stride_hz": shake.f}


# ---------------------------------------------------------------------------
# 2) 방법별 평가
# ---------------------------------------------------------------------------
def _stab_box(C: np.ndarray, box: np.ndarray) -> np.ndarray:
    c = np.array([[box[0] + box[2] / 2, box[1] + box[3] / 2]])
    s = warp_points(np.linalg.inv(C), c)[0]
    return np.array([s[0] - box[2] / 2, s[1] - box[3] / 2, box[2], box[3]], np.float32)


def identify(r: dict, P: dict, tracks: list[dict], C: np.ndarray, net: EmbedNet, tt: tuple, device: str) -> list[dict]:
    model, mu, sd, fmask, comp = tt
    out = []
    for tr in tracks:
        T = len(tr["frames"])
        crops = np.zeros((T, 32, 32, 3), np.uint8)
        stats = np.zeros((T, 6), np.float32)
        boxes = np.full((T, 4), np.nan, np.float32)
        for i, (f, b, mt) in enumerate(zip(tr["frames"], tr["boxes"], tr["matched"])):
            f = int(f)
            if mt and f in P["frames"]:
                img = P["frames"][f]
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
                src = img if img.ndim == 3 else cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
                crops[i], stats[i] = _crop(src, np.asarray(b, np.float32)), _stats(gray, np.asarray(b, np.float32))
                boxes[i] = _stab_box(C[f], np.asarray(b, np.float32))
        emb = np.zeros((T, 128), np.float32)
        idx = np.where(tr["matched"])[0]
        if len(idx):
            emb[idx] = embed_crops(net, crops[idx], device)
        it = {"clip": r["clip_id"], "sensor": r["sensor"], "boxes": boxes, "present": tr["matched"].copy(),
              "stats": stats, "ego": np.zeros((T, 2), np.float32), "emb": emb}
        X, V = make_batch([it], mu, sd, fmask, comp)
        with torch.no_grad():
            p = model(X.to(device), V.to(device))[0, -1].softmax(-1).cpu().numpy()
        lab = label_track({"frames": tr["frames"], "boxes": np.nan_to_num(tr["boxes"]), "matched": tr["matched"]},
                          P["gt_s"], CLASS_TO_ID[r["cls"]])
        out.append({"label": lab["label"], "p": p.tolist(), "n_steps": T})
    return out


def _gt_obs(r: dict, P: dict, C: np.ndarray):
    """GT 궤적(10Hz) → 방법별로 안정화한 관측(영상 폭 %)과 참값(첫 프레임 좌표계)."""
    g = load_gt_track(r["clip_id"])
    W, Hh, n = P["W"], P["H"], P["n"]
    fr, b, p = g["frames"], g["boxes"].astype(np.float64), g["present"].astype(bool)
    T = len(fr)
    obs, tru = np.full((T, 2), np.nan), np.full((T, 2), np.nan)
    po = np.zeros(T, bool)
    for i, f in enumerate(fr):
        f = int(f)
        if not p[i] or f >= n:
            continue
        c = np.array([[b[i, 0] + b[i, 2] / 2, b[i, 1] + b[i, 3] / 2]])
        s = warp_points(P["Htrue"][f], c)
        tru[i] = warp_points(P["Htrue"][0], c)[0]
        if 0 <= s[0, 0] < W and 0 <= s[0, 1] < Hh:      # 흔들려 화면 밖으로 나가면 관측 없음
            obs[i] = warp_points(np.linalg.inv(C[f]), s)[0]
            po[i] = True
    k = 100.0 / W
    size = np.log(np.maximum(np.nan_to_num(b[:, 2:4], nan=1.0), 1.0) * k)
    return obs * k, po, tru * k, p & (fr < n), size, fr


def forecast_and_gimbal(r: dict, P: dict, method: str, fc: dict, device: str) -> dict:
    torch.manual_seed(stable_seed("robot-fc", r["clip_id"]))   # 방법끼리 같은 난수(짝지은 비교 → 잡음 감소)
    C = P["C"][method]
    obs, po, tru, pt, size, fr = _gt_obs(r, P, C)
    obs_f, oko = _fill_small_gaps(obs, po)
    tru_f, okt = _fill_small_gaps(tru, pt)
    size_f, _ = _fill_small_gaps(size, pt)
    sens = np.array([1, 0] if r["sensor"] == "IR" else [0, 1], np.float32)

    def window(e):
        seg = obs_f[e - OBS + 1:e + 1]
        return np.concatenate([seg - seg[-1], np.diff(seg, axis=0, prepend=seg[:1]), size_f[e - OBS + 1:e + 1],
                               np.tile(sens, (OBS, 1))], 1).astype(np.float32)

    res = {"ade": {}, "fde": {}, "minade_flow": None, "n_windows": 0}
    ends = [s + OBS - 1 for s in range(0, len(fr) - OBS - PRED + 1, WIN_STRIDE)
            if oko[s:s + OBS].all() and okt[s:s + OBS + PRED].all()]
    s_ = fc["scale"]
    if ends:
        past = np.stack([window(e) for e in ends])
        fut = np.stack([tru_f[e + 1:e + 1 + PRED] - tru_f[e] for e in ends])
        X = torch.from_numpy(_scale_past(past, s_)).to(device)
        preds = {"kalman": kalman_cv(past, *fc["qr"])}
        with torch.no_grad():
            if "flow" in fc["nets"]:
                smp = fc["nets"]["flow"].sample(X, 20).cpu().numpy() * s_
                preds["flow"] = smp.mean(1)
                res["minade_flow"] = float(np.linalg.norm(smp - fut[:, None], axis=-1).mean(-1).min(1).mean())
            if "det" in fc["nets"]:
                preds["det"] = fc["nets"]["det"].sample(X, 1).cpu().numpy()[:, 0] * s_
        for k_, pr in preds.items():
            d = np.linalg.norm(pr - fut, axis=-1)
            res["ade"][k_], res["fde"][k_] = float(d.mean()), float(d[:, -1].mean())
        res["n_windows"] = len(ends)
    # 로봇 위 PTZ 짐벌: 관측 지연 LAT, 조준점 = 마지막 관측 (+ 흐름정합 예측)
    res["gimbal"] = None
    if oko.all() and okt.all() and len(fr) >= OBS + LAT + 10:
        t_idx = np.arange(OBS - 1 + LAT, len(fr))
        e_idx = t_idx - LAT
        last = obs_f[e_idx]
        aims = {"last": last}
        if "flow" in fc["nets"]:
            X = torch.from_numpy(_scale_past(np.stack([window(e) for e in e_idx]), s_)).to(device)
            with torch.no_grad():
                aims["flow"] = last + fc["nets"]["flow"].sample(X, 20, steps=1).mean(1)[:, LAT - 1].cpu().numpy() * s_
        W = P["W"]
        aspect = P["H"] / W
        half = np.array([ZOOM_W / 2, ZOOM_W * aspect / 2])
        Ct = P["C"]["oracle"]
        gim = {}
        for k_, a in aims.items():
            g = a[0].copy()
            err, inside = [], []
            for j, ti in enumerate(t_idx):
                g = g + np.clip(GAIN * (a[j] - g), -VMAX, VMAX)
                f = int(fr[ti])
                px = warp_points(np.linalg.inv(Ct[f]) @ C[f], (g * W / 100.0)[None])[0] * 100.0 / W
                d = tru_f[ti] - px
                err.append(np.hypot(*d))
                inside.append(bool((np.abs(d) <= half).all()))
            gim[k_] = {"rms": float(np.sqrt(np.mean(np.square(err)))), "in_view": float(np.mean(inside))}
        res["gimbal"] = gim
    # 안정화 오차(표적 위치, 영상 폭 %): e_t = 추정 좌표계의 관측 − 참값.
    #   누적 오차 자체보다 '짧은 시간 동안의 변화'가 추적(0.1초)·예측(1초)에 영향을 준다 → 둘 다 기록
    both = po & pt
    e = obs - tru
    res["stab_err"] = float(np.sqrt(np.mean(np.sum(np.square(e[both]), 1)))) if both.any() else None
    for name, lag in (("stab_rel_100ms", 1), ("stab_rel_1s", 10)):
        ok2 = both[lag:] & both[:-lag]
        res[name] = float(np.sqrt(np.mean(np.sum(np.square(e[lag:][ok2] - e[:-lag][ok2]), 1)))) if ok2.any() else None
    res["obs_frac"] = float(po.sum() / max(1, pt.sum()))
    return res


# ---------------------------------------------------------------------------
# 3) 실행
# ---------------------------------------------------------------------------
def _load_bundles(fold: int, embed_dir: Path, temporal_dir: Path, fc_dir: Path, device: str):
    net = EmbedNet().to(device)
    net.load_state_dict(torch.load(embed_dir / "class" / f"fold{fold}.pt", map_location=device))
    net.eval()
    ck = torch.load(temporal_dir / "main" / "transformer" / f"fold{fold}" / "model.pt", map_location=device, weights_only=False)
    tt = TrackTransformer(FEAT_DIM, 4).to(device)
    tt.load_state_dict(ck["state"])
    tt.eval()
    meta = load_json(fc_dir / f"fold{fold}" / "metrics.json")
    nets = {}
    for name in ("flow", "det"):
        p = fc_dir / f"{name}_fold{fold}.pt"
        if p.exists():
            nn_ = FORECASTERS[name]().to(device)
            nn_.load_state_dict(torch.load(p, map_location=device))
            nets[name] = nn_.eval()
    fc = {"scale": meta["scale"], "qr": tuple(meta.get("kalman_qr", (0.03, 0.05))), "nets": nets}
    return net, (tt, ck["mu"], ck["sd"], feature_mask(ck["kind"]), ck["compensate"]), fc


def _summ_level(clip_rows: list[dict], minutes: float) -> dict:
    out = {}
    for meth in METHODS:
        rows = [c[meth] for c in clip_rows]
        mot = [x["mot"] for x in rows if x.get("mot")]
        tr = [t for x in rows for t in x["tracks"]]
        d = {"n_clips": len(rows)}
        if mot:
            d["mot"] = {k: float(np.mean([x[k] for x in mot])) for k in ("mota", "idf1", "coverage", "idsw")}
            d["mot"]["n_clips"] = len(mot)
        if tr:
            P_ = np.array([t["p"] for t in tr])
            lab = np.array([t["label"] for t in tr])
            pred = P_.argmax(1)
            real = lab >= 0
            d["id"] = {"track_bacc": float(np.mean([np.mean(pred[real & (lab == c)] == c) for c in range(4)
                                                    if (real & (lab == c)).any()])),
                       "false_alarms_per_min": float(((pred == DRONE) & (lab != DRONE)).sum() / max(minutes, 1e-9)),
                       "drone_track_recall": float(np.mean(pred[lab == DRONE] == DRONE)) if (lab == DRONE).any() else None,
                       "n_tracks": int(len(tr)), "clutter_tracks": int((lab == -1).sum())}
        fcr = [x["fc"] for x in rows if x["fc"]["n_windows"]]
        if fcr:
            nw = np.array([x["n_windows"] for x in fcr], float)
            d["forecast"] = {f"ade_{k}": float(np.average([x["ade"][k] for x in fcr], weights=nw)) for k in fcr[0]["ade"]}
            d["forecast"].update({f"fde_{k}": float(np.average([x["fde"][k] for x in fcr], weights=nw)) for k in fcr[0]["fde"]})
            mins = [x["minade_flow"] for x in fcr if x["minade_flow"] is not None]
            if mins:
                d["forecast"]["minade_flow"] = float(np.average(mins, weights=nw[:len(mins)]))
            d["forecast"]["n_windows"] = int(nw.sum())
        gim = [x["fc"]["gimbal"] for x in rows if x["fc"].get("gimbal")]
        if gim:
            d["gimbal"] = {f"{q}_{k}": float(np.mean([g[k][q] for g in gim])) for k in gim[0] for q in ("in_view", "rms")}
            d["gimbal"]["n_clips"] = len(gim)
        for key in ("stab_err", "stab_rel_100ms", "stab_rel_1s"):
            st = [x["fc"][key] for x in rows if x["fc"].get(key) is not None]
            if st:
                d[f"{key}_pct"] = float(np.sqrt(np.mean(np.square(st))))
        d["obs_frac"] = float(np.mean([x["fc"]["obs_frac"] for x in rows])) if rows else None
        out[meth] = d
    return out


def run_robot(m: pd.DataFrame, fold: int, det_weights: Path, imgsz: int, embed_dir: Path, temporal_dir: Path,
              fc_dir: Path, out_dir: Path, levels: list[float], device: str = "cpu", stride: int = 3,
              conf_thr: float = 0.25, max_clips: int | None = None, cfg: GaitConfig = GaitConfig()) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    clips = m[(m.fold == fold) & (m.camera_moving == 0)].sort_values("clip_id")
    if max_clips:
        clips = clips.head(max_clips)
    det = Detector(det_weights, imgsz=imgsz, device=device)
    net, tt, fc = _load_bundles(fold, embed_dir, temporal_dir, fc_dir, device)
    minutes = float(clips.n_video_frames.sum() / FPS / 60)
    summary = {"fold": fold, "levels": levels, "methods": METHODS, "n_clips": int(len(clips)), "video_minutes": minutes,
               "config": {k: getattr(cfg, k) for k in cfg.__dataclass_fields__}, "by_level": {}}
    for L in levels:
        part = out_dir / f"fold{fold}_L{L:g}.json"
        if part.exists():
            summary["by_level"][f"{L:g}"] = load_json(part)
            continue
        t0 = time.time()
        clip_rows, det_items, per_clip = [], [], []
        for r in clips.to_dict("records"):
            P = shake_clip(r, L, det, stride, cfg)
            dd = P["det"]
            for f in sorted(P["frames"]):
                sel = dd["frame"] == f
                det_items.append({"clip": r["clip_id"], "frame": f, "gt": P["gt_s"][f], "box": dd["xywh"][sel].reshape(-1, 4),
                                  "conf": dd["conf"][sel], "cls": dd["cls"][sel]})
            row = {}
            for meth in METHODS:
                C = P["C"][meth]
                tracks = run_tracker_h(dd, C, stride)
                x = {"mot": single_target_mot(tracks, P["prim_s"], sorted(P["frames"])) if r["max_objects"] == 1 else None,
                     "tracks": identify(r, P, tracks, C, net, tt, device),
                     "fc": forecast_and_gimbal(r, P, meth, fc, device)}
                row[meth] = x
            clip_rows.append(row)
            per_clip.append({"clip": r["clip_id"], "sensor": r["sensor"], "cls": r["cls"], "texture": P["texture"],
                             "image_reliable_frac": float(P["resp_ok"].mean()),
                             **{f"stab_{k}": row[k]["fc"].get("stab_err") for k in METHODS},
                             **{f"stab1s_{k}": row[k]["fc"].get("stab_rel_1s") for k in METHODS},
                             **{f"inview_flow_{k}": (row[k]["fc"]["gimbal"] or {}).get("flow", {}).get("in_view") for k in METHODS},
                             **{f"mota_{k}": (row[k]["mot"] or {}).get("mota") for k in METHODS}})
        lv = {"detection": E.summarize(det_items, conf_thr), "methods": _summ_level(clip_rows, minutes),
              "image_reliable_frac": float(np.mean([p["image_reliable_frac"] for p in per_clip])) if per_clip else None,
              "per_clip": per_clip, "seconds": time.time() - t0}
        lv["detection"].pop("per_class", None)
        save_json(lv, part)
        summary["by_level"][f"{L:g}"] = lv
        o = lv["methods"]
        log.info(f"  [robot fold{fold} L={L:g}°] mAP50={lv['detection']['map50']:.3f} "
                 + " ".join(f"{k}:MOTA={o[k].get('mot', {}).get('mota', float('nan')):.2f}" for k in METHODS)
                 + f" ({lv['seconds']:.0f}s)")
    save_json(summary, out_dir / f"fold{fold}.json")
    return summary
