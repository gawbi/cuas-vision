"""Track Transformer와 기준선 학습·평가 (GT 궤적 기반, 5-fold).

공정 비교 원칙
  - 네 모델 모두 같은 토큰·같은 최적화기·같은 스텝 수, 파라미터 수 ±20% 이내
  - 정규화 통계·온도 보정·임계값은 학습/내부검증 데이터에서만 결정(테스트는 평가에만 사용)
  - GT 궤적에 검출기 같은 잡음(박스 흔들림·누락)을 넣어 학습 → 실제 추적 결과에 가까운 입력을 흉내
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, roc_auc_score

from ..common import CLASS_TO_ID, SENSOR_SIZE, get_logger, save_json, set_seed, stable_seed
from ..data.gt_tracks import load_gt_track
from .features import build_tokens, feature_mask
from .models import MODELS, n_params

log = get_logger()
HORIZONS = [1, 3, 5, 10, 15, 30, 60, 90]   # 관측 토큰 수(0.1초 단위)
DRONE = CLASS_TO_ID["DRONE"]


# ---------------------------------------------------------------------------
# 데이터
# ---------------------------------------------------------------------------
def load_clip_arrays(m: pd.DataFrame, clips: list[str], emb_npz) -> list[dict]:
    meta = m.set_index("clip_id")
    E = np.load(emb_npz)
    out = []
    for cid in clips:
        t = load_gt_track(cid)
        first = int(np.argmax(t["present"]))  # 트랙 시작 = 첫 관측 시점
        sl = slice(first, None)
        out.append({"clip": cid, "sensor": meta.at[cid, "sensor"], "y": CLASS_TO_ID[meta.at[cid, "cls"]],
                    "boxes": t["boxes"][sl], "present": t["present"][sl], "stats": t["stats"][sl],
                    "ego": t["ego_cum"][sl], "emb": E[cid][sl].astype(np.float32)})
    return out


def jitter(c: dict, rng: np.random.Generator) -> dict:
    """검출기 오차 흉내: 중심 흔들림(크기의 2~10%), 크기 ±8%, 무작위 누락(0~20%)."""
    b = c["boxes"].copy()
    size = np.nanmax(b[:, 2:4], 1, keepdims=True)
    sig = rng.uniform(0.02, 0.10)
    b[:, :2] += rng.normal(0, sig, (len(b), 2)) * size
    s = np.exp(rng.normal(0, 0.08, (len(b), 1)))
    cx, cy = b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2
    b[:, 2:4] *= s
    b[:, 0], b[:, 1] = cx - b[:, 2] / 2, cy - b[:, 3] / 2
    present = c["present"] & (rng.random(len(b)) > rng.uniform(0, 0.2))
    present[0] = c["present"][0]
    return {**c, "boxes": b, "present": present}


def tokens(c: dict, compensate: bool = True) -> np.ndarray:
    return build_tokens(c["emb"], c["boxes"], c["present"], c["stats"], c["ego"], c["sensor"],
                        SENSOR_SIZE[c["sensor"]][0], compensate)


def fit_norm(clips: list[dict], compensate: bool) -> tuple[np.ndarray, np.ndarray]:
    X = np.concatenate([tokens(c, compensate)[c["present"]] for c in clips])
    mu, sd = X.mean(0), X.std(0) + 1e-6
    mu[-2:], sd[-2:] = 0.0, 1.0  # 센서 원-핫은 그대로
    return mu.astype(np.float32), sd.astype(np.float32)


def make_batch(items: list[dict], mu, sd, fmask, compensate: bool, rng=None, aug: bool = False, max_len: int = 110):
    seqs = []
    for c in items:
        if aug and rng is not None:
            c = jitter(c, rng)
            if rng.random() < 0.5:  # 트랙 중간(관측된 시점)부터 시작하는 창(데이터 증강)
                cand = np.where(c["present"][: max(1, int(0.7 * len(c["present"])))])[0]
                if len(cand):
                    s = int(rng.choice(cand))
                    c = {k: (v[s:] if isinstance(v, np.ndarray) else v) for k, v in c.items()}
        x = (tokens(c, compensate) - mu) / sd
        x[:, ~fmask] = 0.0
        seqs.append((x[:max_len], c["present"][:max_len]))
    T = max(len(s[0]) for s in seqs)
    X = np.zeros((len(seqs), T, len(mu)), np.float32)
    V = np.zeros((len(seqs), T), bool)
    for i, (x, v) in enumerate(seqs):
        X[i, :len(x)], V[i, :len(v)] = x, v
    return torch.from_numpy(X), torch.from_numpy(V)


def balanced_sampler(clips: list[dict], rng: np.random.Generator, n: int) -> list[dict]:
    keys = sorted({(c["sensor"], c["y"]) for c in clips})
    by = {k: [c for c in clips if (c["sensor"], c["y"]) == k] for k in keys}
    pick = rng.choice(len(keys), n)
    return [by[keys[k]][rng.integers(len(by[keys[k]]))] for k in pick]


# ---------------------------------------------------------------------------
# 학습
# ---------------------------------------------------------------------------
def train_model(name: str, train: list[dict], mu, sd, fmask, compensate: bool, cfg: dict, seed: int,
                aug: bool = True, device: str = "cpu"):
    set_seed(seed)
    rng = np.random.default_rng(seed)
    model = MODELS[name](len(mu), 4).to(device)
    steps = cfg.get("epochs", 30) * cfg.get("steps_per_epoch", 40)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.get("lr", 5e-4), weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.get("lr", 5e-4), total_steps=steps, pct_start=0.1)
    model.train()
    for step in range(steps):
        batch = balanced_sampler(train, rng, cfg.get("batch", 32))
        X, V = make_batch(batch, mu, sd, fmask, compensate, rng, aug)
        y = torch.tensor([c["y"] for c in batch])
        logits = model(X.to(device), V.to(device))
        # 모든 관측 시점에서 손실 → 짧게 본 시점에서도 판단하도록 학습(라벨 스무딩 0.05)
        ce = F.cross_entropy(logits.reshape(-1, 4), y.to(device).repeat_interleave(X.shape[1]),
                             label_smoothing=0.05, reduction="none").reshape(X.shape[0], X.shape[1])
        Vd = V.to(device).float()
        loss = ((ce * Vd).sum(1) / Vd.sum(1).clamp(min=1)).mean()
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
    return model


@torch.no_grad()
def predict(model, clips: list[dict], mu, sd, fmask, compensate: bool, device: str = "cpu", shuffle_rng=None):
    """클립마다 시점별 로짓(T,4)."""
    model.eval()
    out = []
    for c in clips:
        X, V = make_batch([c], mu, sd, fmask, compensate)
        if shuffle_rng is not None:   # 순서 섞기 대조: 관측 토큰의 시간 순서를 무작위로
            idx = np.where(V[0].numpy())[0]
            perm = shuffle_rng.permutation(idx)
            X[0, idx] = X[0, perm]
        out.append(model(X.to(device), V.to(device))[0].cpu().numpy())
    return out


def fit_temperature(logits: list[np.ndarray], ys: list[int]) -> float:
    """검증 세트 NLL을 최소로 하는 온도 T(로짓/T) — 확률 보정."""
    L = torch.from_numpy(np.concatenate(logits)).float()
    Y = torch.from_numpy(np.concatenate([np.full(len(l), y) for l, y in zip(logits, ys)])).long()
    best, best_t = 1e9, 1.0
    for t in np.exp(np.linspace(np.log(0.3), np.log(5), 40)):
        nll = F.cross_entropy(L / t, Y).item()
        if nll < best:
            best, best_t = nll, float(t)
    return best_t


def probs_at(logits: list[np.ndarray], temp: float, n: int, vote: bool = False) -> np.ndarray:
    """각 클립에서 n번째 관측 토큰까지 본 시점의 확률(투표 모드는 프레임 확률의 누적 평균)."""
    P = []
    for l in logits:
        p = torch.softmax(torch.from_numpy(l) / temp, -1).numpy()
        k = min(n, len(p)) - 1
        P.append(p[: k + 1].mean(0) if vote else p[k])
    return np.stack(P)


def metrics_from_probs(P: np.ndarray, y: np.ndarray, thr90: float | None = None, thr95: float | None = None) -> dict:
    pred = P.argmax(1)
    bacc = float(np.mean([np.mean(pred[y == c] == c) for c in range(4) if (y == c).any()]))
    res = {"balanced_acc": bacc, "macro_f1": float(f1_score(y, pred, average="macro", labels=list(range(4)))),
           "acc": float(np.mean(pred == y)), "n": int(len(y))}
    isd = (y == DRONE).astype(int)
    if 0 < isd.sum() < len(isd):
        res["drone_auroc"] = float(roc_auc_score(isd, P[:, DRONE]))
    for name, thr in (("far_at_r90", thr90), ("far_at_r95", thr95)):
        if thr is not None and (isd == 0).any():
            res[name] = float(np.mean(P[isd == 0, DRONE] >= thr))
            res[name.replace("far", "recall")] = float(np.mean(P[isd == 1, DRONE] >= thr)) if isd.any() else None
    return res


def recall_threshold(p_drone: np.ndarray, isd: np.ndarray, target: float) -> float:
    """검증 세트에서 드론 재현율 ≥ target 을 만족하는 가장 높은 임계값."""
    s = np.sort(p_drone[isd == 1])
    if len(s) == 0:
        return 0.5
    return float(s[int(np.floor((1 - target) * len(s)))])


def evaluate(logits_val, y_val, logits_test, y_test, vote: bool = False) -> dict:
    temp = fit_temperature(logits_val, y_val) if not vote else 1.0
    out = {"temperature": temp, "by_horizon": {}}
    for n in HORIZONS:
        Pv = probs_at(logits_val, temp, n, vote)
        isd = (np.array(y_val) == DRONE).astype(int)
        t90, t95 = recall_threshold(Pv[:, DRONE], isd, 0.90), recall_threshold(Pv[:, DRONE], isd, 0.95)
        Pt = probs_at(logits_test, temp, n, vote)
        out["by_horizon"][n] = metrics_from_probs(Pt, np.array(y_test), t90, t95)
    Pf = np.stack([torch.softmax(torch.from_numpy(l[-1]) / temp, -1).numpy() for l in logits_test]) if not vote else \
        np.stack([torch.softmax(torch.from_numpy(l), -1).numpy().mean(0) for l in logits_test])
    out["full_track"] = metrics_from_probs(Pf, np.array(y_test))
    return out


VARIANTS = {
    # 이름: (특징 묶음, 카메라 운동 보정, 잡음 증강, 학습할 모델들)
    "main": ("all", True, True, ["frame", "meanpool", "gru", "transformer"]),
    "motion": ("motion", True, True, ["transformer"]),
    "motion_raw": ("motion", False, True, ["transformer"]),
    "appearance": ("appearance", True, True, ["transformer"]),
    "size": ("size", True, True, ["transformer"]),
    "no_aug": ("all", True, False, ["transformer"]),
}


def run_fold(m: pd.DataFrame, fold: int, emb_npz: Path, out_root: Path, cfg: dict, variants: list[str],
             device: str = "cpu", models_only: list[str] | None = None, replicate: int = 0) -> None:
    """replicate r > 0: 같은 설정을 다른 시드로 다시 학습(결과는 fold{k}_r{r}/ — 시드 간 분산 보고용)."""
    tr_ids = m[(m.fold != fold) & (m[f"val_of_{fold}"] == 0)].clip_id.tolist()
    va_ids = m[(m.fold != fold) & (m[f"val_of_{fold}"] == 1)].clip_id.tolist()
    te_ids = m[m.fold == fold].clip_id.tolist()
    train, val, test = (load_clip_arrays(m, ids, emb_npz) for ids in (tr_ids, va_ids, te_ids))
    for var in variants:
        kind, comp, aug, models = VARIANTS[var]
        mu, sd = fit_norm(train, comp)
        fmask = feature_mask(kind)
        for name in models:
            if models_only and name not in models_only:
                continue
            d = out_root / var / name / (f"fold{fold}" if replicate == 0 else f"fold{fold}_r{replicate}")
            if (d / "metrics.json").exists():
                continue
            seed = stable_seed("temporal", var, name, fold) if replicate == 0 else stable_seed("temporal", var, name, fold, replicate)
            model = train_model(name, train, mu, sd, fmask, comp, cfg, seed, aug, device)
            lv = predict(model, val, mu, sd, fmask, comp, device)
            lt = predict(model, test, mu, sd, fmask, comp, device)
            yv, yt = [c["y"] for c in val], [c["y"] for c in test]
            res = {"model": name, "variant": var, "fold": fold, "replicate": replicate, "params": n_params(model),
                   "eval": evaluate(lv, yv, lt, yt)}
            if name == "frame":
                res["eval_vote"] = evaluate(lv, yv, lt, yt, vote=True)
            if name in ("transformer", "gru") and var == "main":
                ls = predict(model, test, mu, sd, fmask, comp, device, np.random.default_rng(seed))
                res["eval_shuffled"] = evaluate(lv, yv, ls, yt)["full_track"]
            d.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(d / "test_logits.npz", **{c["clip"]: l for c, l in zip(test, lt)})
            if name == "transformer" and var == "main" and replicate == 0:
                torch.save({"state": model.state_dict(), "mu": mu, "sd": sd, "kind": kind, "compensate": comp},
                           d / "model.pt")
            save_json(res, d / "metrics.json")
            h = res["eval"]["by_horizon"]
            log.info(f"  [temporal {var}/{name} fold{fold}] bacc@1={h[1]['balanced_acc']:.3f} "
                     f"@10={h[10]['balanced_acc']:.3f} @30={h[30]['balanced_acc']:.3f} "
                     f"full={res['eval']['full_track']['balanced_acc']:.3f}")
