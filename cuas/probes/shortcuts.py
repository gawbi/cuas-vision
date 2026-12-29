"""지름길(shortcut) 학습 점검 — '표적을 안 보고도' 클래스를 맞힐 수 있는가?

맞힐 수 있다면 모델 성능 일부는 표적 자체가 아니라 데이터 수집 방식의 편향에서 온 것이다.
1) 카메라 운동만: 클립의 카메라 이동 통계 → 로지스틱 회귀
2) 메타데이터만: 파일 크기·프레임당 비트·배경 질감 → 로지스틱 회귀
3) 크기만: 표적 박스의 중앙 크기·종횡비 → 로지스틱 회귀
4) 배경만: 표적 박스를 지운 프레임 → 작은 CNN (출처 탐지: 가시광 유튜브 vs 자체 촬영도 함께)
모두 같은 5-fold로 평가하고 균형 정확도(무작위 = 0.25)를 보고한다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..common import CLASS_TO_ID, RAW_DIR, SENSOR_SIZE, YOLO_DIR, get_logger, imread_any, load_json, set_seed
from ..common import CACHE_DIR

log = get_logger()


def _bacc(y, p):
    return float(np.mean([np.mean(p[y == c] == c) for c in np.unique(y)]))


def tabular_probes(m: pd.DataFrame) -> dict:
    m = m.copy()
    m["file_bytes"] = [(RAW_DIR / v).stat().st_size for v in m.video]
    m["bytes_per_frame"] = m.file_bytes / m.n_video_frames
    m["log_w"] = np.log(m.w_med / [SENSOR_SIZE[s][0] for s in m.sensor])
    m["log_h"] = np.log(m.h_med / [SENSOR_SIZE[s][0] for s in m.sensor])
    sets = {
        "camera_motion": ["ego_median_px", "ego_p90_px", "ego_moving_frac", "ego_total_px"],
        "metadata": ["bytes_per_frame", "texture_mean"],
        "size": ["log_w", "log_h"],
    }
    y = m.cls.map(CLASS_TO_ID).values
    out = {}
    for name, cols in sets.items():
        res = {}
        for sensor in ("IR", "V", "ALL"):
            sel = (m.sensor == sensor).values if sensor != "ALL" else np.ones(len(m), bool)
            X = np.c_[m.loc[sel, cols].values, (m.loc[sel, "sensor"] == "IR").values]
            pred = np.full(sel.sum(), -1)
            folds = m.loc[sel, "fold"].values
            for k in range(5):
                te, tr = folds == k, folds != k
                if te.sum() == 0 or len(np.unique(y[sel][tr])) < 2:
                    continue
                clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
                clf.fit(X[tr], y[sel][tr])
                pred[te] = clf.predict(X[te])
            done = pred >= 0
            res[sensor] = _bacc(y[sel][done], pred[done]) if done.any() else None
        out[name] = res
    return out


# ---------------------------------------------------------------------------
# 배경만 보는 CNN
# ---------------------------------------------------------------------------
class TinyCNN(nn.Module):
    def __init__(self, n_out: int):
        super().__init__()
        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
        self.f = nn.Sequential(blk(3, 16), blk(16, 32), blk(32, 64), blk(64, 64), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.h = nn.Linear(64, n_out)

    def forward(self, x):
        return self.h(self.f(x))


def masked_frames(m: pd.DataFrame, per_clip: int = 8, size: int = 64) -> dict:
    """클립마다 프레임 per_clip장: GT 박스(전 객체)를 주변 중앙값으로 덮고 흐리게 한 뒤 64×64로."""
    import cv2

    X, clip_idx = [], []
    for ci, r in enumerate(m.itertuples()):
        files = sorted((YOLO_DIR / "images" / r.clip_id).glob("*.jpg"))
        files = files[:: max(1, len(files) // per_clip)][:per_clip]
        frames = load_json(CACHE_DIR / "labels" / f"{r.clip_id}.json")["frames"]
        for f in files:
            img = imread_any(f)
            t = int(f.stem.rsplit("_f", 1)[1])
            med = np.median(img.reshape(-1, 3), 0)
            for x, y, w, h, _ in frames[t]:
                x0, y0 = int(max(0, x - w * 0.5)), int(max(0, y - h * 0.5))
                x1, y1 = int(min(img.shape[1], x + w * 1.5)), int(min(img.shape[0], y + h * 1.5))
                img[y0:y1, x0:x1] = med
            img = cv2.GaussianBlur(cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA), (3, 3), 0)
            X.append(img); clip_idx.append(ci)
    return {"X": np.stack(X), "clip": np.array(clip_idx)}


def background_probe(m: pd.DataFrame, epochs: int = 6, folds=(0, 1, 2, 3, 4), device: str = "cpu") -> dict:
    data = masked_frames(m)
    Xall = torch.from_numpy(data["X"]).permute(0, 3, 1, 2).float() / 255.0
    y_clip = m.cls.map(CLASS_TO_ID).values
    yt = torch.from_numpy(y_clip[data["clip"]]).long()
    src = (m.source.values == "youtube").astype(int)
    pred_cls = np.full(len(m), -1)
    p_src = np.full(len(m), np.nan)
    for k in folds:
        set_seed(100 + k)
        tr = np.where(m.fold.values[data["clip"]] != k)[0]
        te_clips = np.where(m.fold.values == k)[0]
        for task in ("cls", "src"):
            net = TinyCNN(4 if task == "cls" else 2).to(device)
            opt = torch.optim.Adam(net.parameters(), 2e-3)
            target = yt if task == "cls" else torch.from_numpy(src[data["clip"]]).long()
            idx_pool = tr if task == "cls" else tr[m.sensor.values[data["clip"][tr]] == "V"]
            w = torch.bincount(target[idx_pool], minlength=4 if task == "cls" else 2).float()
            w = (w.sum() / w.clamp(min=1)).to(device)
            for _ in range(epochs):
                perm = np.random.permutation(idx_pool)
                for i in range(0, len(perm), 128):
                    b = perm[i:i + 128]
                    x = Xall[b].to(device)
                    x = torch.where(torch.rand(len(b), 1, 1, 1, device=device) < 0.5, x.flip(3), x)
                    loss = F.cross_entropy(net(x), target[b].to(device), weight=w)
                    opt.zero_grad(); loss.backward(); opt.step()
            net.eval()
            with torch.no_grad():
                for ci in te_clips:
                    sel = np.where(data["clip"] == ci)[0]
                    pr = net(Xall[sel].to(device)).softmax(1).mean(0).cpu().numpy()
                    if task == "cls":
                        pred_cls[ci] = int(pr.argmax())
                    elif m.sensor.values[ci] == "V":
                        p_src[ci] = float(pr[1])
    done = pred_cls >= 0
    res = {"background_only_bacc": _bacc(y_clip[done], pred_cls[done])}
    for s in ("IR", "V"):
        sel = done & (m.sensor.values == s)
        res[f"background_only_bacc_{s}"] = _bacc(y_clip[sel], pred_cls[sel])
    vs = ~np.isnan(p_src)
    if vs.any() and len(np.unique(src[vs])) == 2:
        res["source_auroc_V"] = float(roc_auc_score(src[vs], p_src[vs]))
    return res
